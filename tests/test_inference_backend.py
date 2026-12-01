from __future__ import annotations

from types import SimpleNamespace

import torch
import pytest

from enhance_dream.audio_backend import (
    AudioBackend,
    UnloadedWaveformDecoder,
    WavTokenizerDecoderAdapter,
    WavTokenizerTargetAdapter,
)
from enhance_dream.inference import (
    enhance_one_file,
    _peak_normalize_waveform,
    normalize_decode_strategy,
    resolve_audio_backend,
    restore_codes,
    restore_waveform_chunked,
    restore_waveform_chunks,
    restore_waveforms_varlen,
    uses_native_varlen_restore,
    _chunk_starts,
    _varlen_chunk_starts,
    _entropy_confidence,
    _late_slow_ratio,
    _reconsider_visible_count,
    _select_winner_positions,
    _winner_step_commits,
)


def test_peak_normalize_waveform_matches_per_file_training_rule():
    wav = torch.tensor([[-0.25, 0.5, -0.125]], dtype=torch.float32)
    normalized = _peak_normalize_waveform(wav)
    assert torch.equal(normalized, torch.tensor([[-0.5, 1.0, -0.25]]))


def test_peak_normalize_waveform_keeps_silence_finite():
    normalized = _peak_normalize_waveform(torch.zeros(1, 16))
    assert torch.equal(normalized, torch.zeros(1, 16))


@pytest.mark.parametrize("normalization,expected_peak", [("none", 0.125), ("peak", 1.0)])
@pytest.mark.parametrize("peak_guard", [False, True])
def test_inference_gain_policy_and_pcm_export(tmp_path, normalization, expected_peak, peak_guard):
    import soundfile as sf

    class GainDecoder(_StubSenseDecoder):
        def decode_to_wav(self, codes, *, condition_wav, **kwargs):
            self.condition_peak = float(condition_wav.abs().max())
            wave = torch.zeros_like(condition_wav)
            wave[:, :4] = torch.tensor([2., 1., -2., -1.])
            return wave

    decoder = GainDecoder()
    tokenizer = _StubS3Tokenizer()
    backend = AudioBackend(name="s3_sense", tokenizer=tokenizer, decoder=decoder,
                           codebook_size=4096, token_rate=50.)
    src, dst = tmp_path / "quiet.wav", tmp_path / "enhanced.wav"
    sf.write(src, torch.full((12000,), .125).numpy(), 24000, subtype="FLOAT")
    info = enhance_one_file(str(src), str(dst), audio_backend=backend, model=_StubModel(),
        source_sample_rate=24000, steps=1, chunk_seconds=1., overlap_seconds=0.,
        variable_length=True, noisy_normalization=normalization, output_peak_guard=peak_guard)
    wave, sr = sf.read(dst)
    assert decoder.condition_peak == expected_peak
    assert info['output_peak_before_guard'] == 2.
    assert info['noisy_normalization'] == normalization
    assert info['output_gain'] == (.999 / 2 if peak_guard else 1.)
    assert sr == 24000 and len(wave) == 12000
    if not peak_guard:
        # Corrected paper run retains historical PCM16 export; only input gain changes.
        assert wave[:4].tolist() == [32767 / 32768, 32767 / 32768, -1., -1.]
        return
    assert abs(wave).max() < 1.
    # One shared gain preserves waveform ratios; hard clipping would give 1:1.
    assert wave[0] / wave[1] == pytest.approx(2., abs=1e-4)
    assert wave[2] / wave[3] == pytest.approx(2., abs=1e-4)


class _StubCodec:
    def __init__(self):
        self.sample_rate = 24000
        self.device = torch.device("cpu")
        self.decode_calls = []

    def encode_wav(self, wav: torch.Tensor) -> torch.LongTensor:
        # ~75 token/s * duration
        frames = max(1, int(wav.shape[-1] / 24000 * 75))
        return torch.zeros(wav.shape[0], frames, dtype=torch.long)

    def encode_wav_with_lengths(self, wav, *, sample_rate=None, valid_lengths=None):
        del sample_rate
        codes = self.encode_wav(wav)
        if valid_lengths is None:
            return codes, torch.full((codes.shape[0],), codes.shape[1], dtype=torch.long)
        hop = int(round(24000 / 75))
        code_lens = (valid_lengths.long() + hop - 1) // hop
        return codes, torch.clamp(code_lens, min=1, max=codes.shape[1])

    def decode_codes(self, codes: torch.LongTensor) -> torch.Tensor:
        self.decode_calls.append(tuple(codes.shape))
        return torch.zeros(codes.shape[0], 24000)


class _StubS3Tokenizer:
    backend_name = "s3_sense"
    sample_rate = 24000
    codebook_size = 4096
    token_rate = 50.0
    device = torch.device("cpu")

    def encode_wav(self, wav: torch.Tensor) -> torch.LongTensor:
        frames = max(1, int(wav.shape[-1] / 24000 * 50))
        return torch.zeros(wav.shape[0], frames, dtype=torch.long)

    def encode_wav_with_lengths(self, wav, *, sample_rate=None, valid_lengths=None):
        del sample_rate
        if valid_lengths is None:
            codes = self.encode_wav(wav)
            return codes, torch.full((codes.shape[0],), codes.shape[1], dtype=torch.long)
        lengths = []
        for i in range(wav.shape[0]):
            n = int(valid_lengths[i])
            lengths.append(max(1, int(n / 24000 * self.token_rate)))
        L = max(lengths)
        return torch.zeros(wav.shape[0], L, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


class _StubSenseDecoder:
    backend_name = "s3_sense"
    sample_rate = 24000
    device = torch.device("cpu")

    def __init__(self):
        self.calls = []

    def decode_to_wav(
        self, codes, *, condition_wav=None, condition_sample_rate=None, valid_lengths=None, code_lengths=None
    ):
        if condition_wav is None:
            raise ValueError("condition_wav required")
        self.calls.append(
            {
                "codes": tuple(codes.shape),
                "condition": tuple(condition_wav.shape),
                "condition_sum": float(condition_wav.sum()),
                "sr": condition_sample_rate,
                "valid_lengths": None if valid_lengths is None else tuple(int(x) for x in valid_lengths),
                "code_lengths": None if code_lengths is None else tuple(int(x) for x in code_lengths),
            }
        )
        return torch.zeros(codes.shape[0], condition_wav.shape[-1])


class _StubS3Tokenizer16(_StubS3Tokenizer):
    sample_rate = 16000

    def encode_wav(self, wav: torch.Tensor) -> torch.LongTensor:
        frames = max(1, int(wav.shape[-1] / self.sample_rate * self.token_rate))
        return torch.zeros(wav.shape[0], frames, dtype=torch.long)


class _StubSenseDecoder24(_StubSenseDecoder):
    sample_rate = 24000

    def decode_to_wav(
        self, codes, *, condition_wav=None, condition_sample_rate=None, valid_lengths=None, code_lengths=None
    ):
        super().decode_to_wav(
            codes,
            condition_wav=condition_wav,
            condition_sample_rate=condition_sample_rate,
            valid_lengths=valid_lengths,
            code_lengths=code_lengths,
        )
        out_length = int(round(condition_wav.shape[-1] * self.sample_rate / condition_sample_rate))
        return torch.zeros(codes.shape[0], out_length)


class _StubModel:
    device = torch.device("cpu")
    mask_token_id = 4096
    is_audio_only = True

    def eval(self):
        return self

    def encode_condition(self, wav, sample_rate, target_len, valid_lengths=None, code_lengths=None):
        del sample_rate, valid_lengths, code_lengths
        return torch.zeros(wav.shape[0], target_len, 8)

    def _encode_condition_with_mask(
        self, wav, sample_rate, target_len, valid_lengths=None, code_lengths=None
    ):
        embeds = self.encode_condition(
            wav, sample_rate, target_len, valid_lengths=valid_lengths, code_lengths=code_lengths
        )
        if valid_lengths is None and code_lengths is None:
            return embeds, None
        ls = embeds.shape[1]
        if code_lengths is not None:
            mask = torch.arange(ls).unsqueeze(0) < code_lengths.unsqueeze(1)
        else:
            mask = torch.ones(embeds.shape[0], ls, dtype=torch.bool)
        return embeds, mask

    def generation_inputs(self, condition_embeds, target):
        b, l = target.shape
        h = condition_embeds.shape[-1]
        embeds = torch.zeros(b, l, h)
        mask = torch.ones(b, l, dtype=torch.bool)
        pos = torch.arange(l).unsqueeze(0).expand(b, -1)
        return embeds, mask, pos, 0

    def forward_audio_logits(self, inputs_embeds, attention_mask, position_ids):
        del attention_mask, position_ids
        b, t, _ = inputs_embeds.shape
        logits = torch.zeros(b, t, 4096)
        logits[..., 0] = 10.0
        return logits, None

    def audio_codes_to_lm_ids(self, codes):
        return codes

    def lm_ids_to_audio_codes(self, ids):
        return ids


def test_resolve_audio_backend_from_legacy_codec():
    codec = _StubCodec()
    backend = resolve_audio_backend(codec=codec)
    assert backend.name == "wavtokenizer"
    assert backend.legacy_codec is codec


def test_resolve_requires_backend_or_codec():
    with pytest.raises(ValueError, match="audio_backend"):
        resolve_audio_backend()


def test_chunked_s3_16k_input_stitches_24k_decoder_output():
    tokenizer = _StubS3Tokenizer16()
    decoder = _StubSenseDecoder24()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    out, info = restore_waveform_chunked(
        torch.zeros(32000),
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=16000,
        chunk_seconds=1.0,
        overlap_seconds=0.25,
        chunk_batch_size=1,
        steps=1,
    )
    assert out.shape == (48000,)
    assert info["output_sample_rate"] == 24000
    assert decoder.calls
    # Dream path is 16 kHz; CFM condition is upsampled to the 24 kHz decoder rate.
    assert all(call["sr"] == 24000 for call in decoder.calls)
    assert all(call["condition"][1] == 24000 for call in decoder.calls)


def test_chunked_s3_16k_uses_native_24k_cfm_condition():
    """CFM should see a caller-supplied 24 kHz condition, not a 16k→24k upsample of Dream."""
    tokenizer = _StubS3Tokenizer16()
    decoder = _StubSenseDecoder24()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    dream = torch.zeros(32000)
    # Distinct marker energy only on the native 24 kHz condition.
    cfm = torch.full((48000,), 2.0)
    restore_waveform_chunked(
        dream,
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=16000,
        chunk_seconds=1.0,
        overlap_seconds=0.0,
        chunk_batch_size=1,
        steps=1,
        cfm_condition_wav=cfm,
        cfm_condition_sample_rate=24000,
    )
    assert decoder.calls
    assert all(call["sr"] == 24000 for call in decoder.calls)
    assert all(call["condition"][1] == 24000 for call in decoder.calls)
    assert all(call["condition_sum"] == 48000.0 for call in decoder.calls)


def test_restore_wavtokenizer_path_ignores_condition():
    codec = _StubCodec()
    backend = resolve_audio_backend(codec=codec)
    wav = torch.zeros(2, 24000)
    out, n_tokens = restore_waveform_chunks(
        wav,
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        steps=1,
    )
    assert out.shape[0] == 2
    assert out.shape[1] == 24000
    assert n_tokens > 0
    assert codec.decode_calls


def test_restore_s3_sense_passes_noisy_condition():
    tokenizer = _StubS3Tokenizer()
    decoder = _StubSenseDecoder()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    wav = torch.zeros(1, 24000)
    out, n_tokens = restore_waveform_chunks(
        wav,
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        steps=1,
    )
    assert out.shape == (1, 24000)
    assert n_tokens > 0
    assert decoder.calls[0]["condition"] == (1, 24000)
    assert decoder.calls[0]["sr"] == 24000
    assert decoder.calls[0]["condition_sum"] == 0.0


def test_restore_s3_sense_uses_cfm_condition_override():
    tokenizer = _StubS3Tokenizer()
    decoder = _StubSenseDecoder()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    noisy = torch.zeros(1, 24000)
    clean = torch.ones(1, 24000)
    restore_waveform_chunks(
        noisy,
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        steps=1,
        cfm_condition_wav=clean,
    )
    assert decoder.calls[0]["condition"] == (1, 24000)
    assert decoder.calls[0]["condition_sum"] == 24000.0


def test_restore_chunked_uses_cfm_condition_override():
    tokenizer = _StubS3Tokenizer()
    decoder = _StubSenseDecoder()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    noisy = torch.zeros(48000)
    clean = torch.ones(48000)
    restore_waveform_chunked(
        noisy,
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        chunk_seconds=1.0,
        overlap_seconds=0.0,
        chunk_batch_size=1,
        steps=1,
        cfm_condition_wav=clean,
    )
    assert len(decoder.calls) == 2
    assert all(call["condition_sum"] == 24000.0 for call in decoder.calls)


def test_fixed_length_chunked_pads_short_clip():
    tokenizer = _StubS3Tokenizer()
    decoder = _StubSenseDecoder()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    native = 12000  # 0.5 s; fixed window is 1.0 s
    wav_out, info = restore_waveform_chunked(
        torch.zeros(native),
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        chunk_seconds=1.0,
        overlap_seconds=0.0,
        chunk_batch_size=1,
        steps=1,
    )
    assert wav_out.numel() == native
    assert info["num_chunks"] == 1
    assert info["restore_mode"] == "fixed_length"
    assert decoder.calls[0]["condition"] == (1, 24000)


def test_varlen_keeps_native_length():
    tokenizer = _StubS3Tokenizer()
    decoder = _StubSenseDecoder()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    native = 12000
    parts, info = restore_waveforms_varlen(
        [torch.zeros(native)],
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        steps=1,
    )
    assert parts[0].numel() == native
    assert info["restore_mode"] == "variable_length"
    assert decoder.calls[0]["condition"] == (1, native)
    assert decoder.calls[0]["valid_lengths"] == (native,)


def test_varlen_batch_uses_padding_mask_lengths():
    tokenizer = _StubS3Tokenizer()
    decoder = _StubSenseDecoder()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    short, long = 12000, 24000
    parts, info = restore_waveforms_varlen(
        [torch.zeros(short), torch.ones(long)],
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        steps=1,
        cfm_wavs=[torch.zeros(short), torch.ones(long)],
    )
    assert parts[0].numel() == short
    assert parts[1].numel() == long
    assert info["file_batch_size"] == 2
    assert decoder.calls[0]["condition"] == (2, long)
    assert decoder.calls[0]["valid_lengths"] == (short, long)


def test_varlen_wavtokenizer_decodes_valid_code_spans():
    codec = _StubCodec()
    backend = resolve_audio_backend(codec=codec)
    restore_waveforms_varlen(
        [torch.zeros(12000), torch.zeros(24000)],
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        steps=1,
    )
    # hop=320 at 75 Hz → 38 vs 75 tokens. Must not decode the padded 2x75 rectangle.
    assert codec.decode_calls
    assert (2, 75) not in codec.decode_calls
    assert (1, 38) in codec.decode_calls
    assert (1, 75) in codec.decode_calls


def test_restore_codes_does_not_fill_padding():
    model = _StubModel()
    cond = torch.zeros(2, 4, 8)
    out = restore_codes(
        model,
        cond,
        4,
        steps=4,
        code_lengths=torch.tensor([2, 4]),
    )
    assert out.shape == (2, 4)
    assert torch.equal(out[0, 2:], torch.zeros(2, dtype=out.dtype))


def test_unloaded_decoder_rejected_at_decode():
    tokenizer = _StubS3Tokenizer()
    decoder = UnloadedWaveformDecoder(backend_name="s3_sense", sample_rate=24000, device="cpu")
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
    )
    with pytest.raises(RuntimeError, match="was not loaded"):
        restore_waveform_chunks(
            torch.zeros(1, 24000),
            audio_backend=backend,
            model=_StubModel(),
            source_sample_rate=24000,
            steps=1,
        )


def test_infer_batch_compat_guard_helper():
    from enhance_dream.audio_backend import assert_compatible_audio_backend

    wav = {
        "audio_backend": "wavtokenizer",
        "tokenizer_type": "wavtokenizer",
        "token_rate": 75.0,
        "codebook_size": 4096,
    }
    s3 = {
        "audio_backend": "s3_sense",
        "tokenizer_type": "s3_sense",
        "token_rate": 50.0,
        "codebook_size": 4096,
    }
    with pytest.raises(ValueError, match="Incompatible audio backend"):
        assert_compatible_audio_backend(wav, s3, context="infer")


def test_normalize_decode_strategy():
    assert normalize_decode_strategy("legacy") == "legacy"
    assert normalize_decode_strategy("WINNER") == "winner"
    assert normalize_decode_strategy("ReConsider") == "reconsider"
    with pytest.raises(ValueError, match="Unknown decode_strategy"):
        normalize_decode_strategy("beam")


def test_winner_late_slow_commits_more_early_than_late():
    # late_slow = 1-(1-t)^2: commit rate is higher early, then slows (name: late_slow).
    assert _late_slow_ratio(0.25) > 0.25
    assert _late_slow_ratio(0.75) > 0.75
    assert abs(_late_slow_ratio(1.0) - 1.0) < 1e-9

    L, steps = 225, 32
    early = sum(_winner_step_commits(L, steps, i) for i in range(8))
    late = sum(_winner_step_commits(L, steps, i) for i in range(24, 32))
    assert early > late
    assert sum(_winner_step_commits(L, steps, i) for i in range(steps)) == L


def test_reconsider_s_curve_visible_budget_is_monotonic_and_complete():
    assert [_reconsider_visible_count(100, 4, i) for i in range(4)] == [15, 50, 85, 100]
    counts = [_reconsider_visible_count(225, 32, i) for i in range(32)]
    assert counts == sorted(counts)
    assert counts[0] >= 1
    assert counts[-1] == 225


def test_winner_seg25_spreads_across_segments():
    # Global rank prefers the start of the sequence; seg25 should still pull from later bins.
    order = list(range(90))
    chosen = _select_winner_positions(
        order,
        num_tokens=90,
        committed_count=0,
        target_commits=9,
        segments=9,
    )
    assert len(chosen) == 9
    # One from each 10-token segment when base=1.
    assert chosen == [0, 10, 20, 30, 40, 50, 60, 70, 80]

    # After 25% committed, fall back to global top-k.
    global_chosen = _select_winner_positions(
        order,
        num_tokens=90,
        committed_count=23,
        target_commits=5,
        segments=9,
    )
    assert global_chosen == [0, 1, 2, 3, 4]


def test_entropy_confidence_prefers_peaked_distribution():
    peaked = torch.zeros(2, 4)
    peaked[0, 0] = 1.0
    peaked[1, :] = 0.25
    scores = _entropy_confidence(peaked, vocab_size=4)
    assert scores[0] > scores[1]


class _VaryingLogitsModel(_StubModel):
    """Logits where max-prob and entropy rankings disagree on early commits."""

    def forward_audio_logits(self, inputs_embeds, attention_mask, position_ids):
        del attention_mask, position_ids
        b, t, _ = inputs_embeds.shape
        logits = torch.full((b, t, 8), -5.0)
        # Position 0: peaked on class 1 (high pmax + high entropy-confidence).
        logits[:, 0, 1] = 8.0
        # Position 1: flatter but still argmax=2; lower entropy-confidence than pos0.
        logits[:, 1, :] = 0.0
        logits[:, 1, 2] = 1.0
        # Remaining positions: mild peak on class 3.
        logits[:, 2:, 3] = 3.0
        return logits, None


class _ReconsideringLogitsModel(_StubModel):
    """Later high-confidence proposals can displace an early visible token."""

    def __init__(self):
        self.forward_calls = 0

    def forward_audio_logits(self, inputs_embeds, attention_mask, position_ids):
        del attention_mask, position_ids
        self.forward_calls += 1
        b, t, _ = inputs_embeds.shape
        logits = torch.zeros(b, t, 8)

        if self.forward_calls == 1:
            # The first visible budget is one token, so position 0 wins.
            codes = (1, 2, 3, 4)
            strengths = (4.0, 3.0, 2.0, 1.0)
        elif self.forward_calls == 2:
            # The three newly predicted positions now outrank cached position 0,
            # forcing position 0 back to MASK under reconsider's global top-k.
            codes = (1, 2, 3, 4)
            strengths = (1.0, 12.0, 11.0, 10.0)
        else:
            # Once reconsidered, position 0 receives a different prediction.
            codes = (7, 2, 3, 4)
            strengths = (12.0, 11.0, 10.0, 9.0)

        for pos, (code, strength) in enumerate(zip(codes, strengths)):
            logits[:, pos, code] = strength
        return logits, None


def test_restore_codes_all_strategies_fill():
    model = _VaryingLogitsModel()
    cond = torch.zeros(1, 4, 8)
    legacy = restore_codes(model, cond, 4, steps=4, decode_strategy="legacy")
    winner = restore_codes(model, cond, 4, steps=4, decode_strategy="winner", winner_segments=2)
    reconsider = restore_codes(model, cond, 4, steps=4, decode_strategy="reconsider")
    assert legacy.shape == (1, 4)
    assert winner.shape == (1, 4)
    assert reconsider.shape == (1, 4)
    assert not (legacy == model.mask_token_id).any()
    assert not (winner == model.mask_token_id).any()
    assert not (reconsider == model.mask_token_id).any()


def test_reconsider_can_replace_a_previously_visible_token():
    cond = torch.zeros(1, 4, 8)
    legacy = restore_codes(
        _ReconsideringLogitsModel(), cond, 4, steps=3, decode_strategy="legacy"
    )
    reconsider = restore_codes(
        _ReconsideringLogitsModel(), cond, 4, steps=3, decode_strategy="reconsider"
    )
    assert int(legacy[0, 0]) == 1
    assert int(reconsider[0, 0]) == 7


def test_restore_waveform_chunks_accepts_winner_strategy():
    codec = _StubCodec()
    backend = resolve_audio_backend(codec=codec)
    out, n_tokens = restore_waveform_chunks(
        torch.zeros(1, 24000),
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        steps=2,
        decode_strategy="winner",
        winner_segments=3,
    )
    assert out.shape == (1, 24000)
    assert n_tokens > 0


def test_restore_waveform_chunks_allows_16k_source_24k_backend():
    """16 kHz Dream + 24 kHz WavTokenizer: long clips must chunk+stitch."""

    class _RateAwareCodec(_StubCodec):
        def decode_codes(self, codes: torch.LongTensor) -> torch.Tensor:
            # 75 token/s @ 24 kHz → 320 samples/token
            return torch.zeros(codes.shape[0], int(codes.shape[1]) * 320)

    codec = _RateAwareCodec()
    backend = resolve_audio_backend(codec=codec)
    # 12 s @ 16 kHz with 10 s cap / 1 s overlap → 2 chunks
    out, info = restore_waveform_chunked(
        torch.zeros(16000 * 12),
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=16000,
        chunk_seconds=10.0,
        overlap_seconds=1.0,
        chunk_batch_size=1,
        steps=1,
        variable_length=True,
    )
    assert info["restore_mode"] == "variable_length_chunked"
    assert info["num_chunks"] == 2
    assert info["output_sample_rate"] == 24000
    assert out.ndim == 1
    assert out.numel() == 24000 * 12


def test_uses_native_varlen_restore_respects_train_cap():
    sr = 24000
    assert uses_native_varlen_restore(240000, sample_rate=sr, max_seconds=10.0, variable_length=True)
    assert not uses_native_varlen_restore(240001, sample_rate=sr, max_seconds=10.0, variable_length=True)
    assert not uses_native_varlen_restore(12000, sample_rate=sr, max_seconds=10.0, variable_length=False)


def test_enhance_one_file_varlen_short_keeps_native_length(tmp_path):
    import soundfile as sf

    tokenizer = _StubS3Tokenizer()
    decoder = _StubSenseDecoder()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    native = 12000
    src = tmp_path / "short.wav"
    out = tmp_path / "short_out.wav"
    sf.write(str(src), torch.zeros(native).numpy(), 24000)
    info = enhance_one_file(
        str(src),
        str(out),
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        chunk_seconds=1.0,
        overlap_seconds=0.0,
        chunk_batch_size=1,
        steps=1,
        variable_length=True,
    )
    assert info["restore_mode"] == "variable_length"
    assert info["num_chunks"] == 1
    assert info["input_samples"] == native
    assert decoder.calls[0]["condition"] == (1, native)
    wav, sr = sf.read(str(out))
    assert sr == 24000
    assert len(wav) == native


def test_enhance_one_file_varlen_long_chunks_to_cap(tmp_path):
    import soundfile as sf

    tokenizer = _StubS3Tokenizer()
    decoder = _StubSenseDecoder()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    native = 48000  # 2.0 s, cap 1.0 s → 2 chunks, no overlap
    src = tmp_path / "long.wav"
    out = tmp_path / "long_out.wav"
    sf.write(str(src), torch.zeros(native).numpy(), 24000)
    info = enhance_one_file(
        str(src),
        str(out),
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        chunk_seconds=1.0,
        overlap_seconds=0.0,
        chunk_batch_size=1,
        steps=1,
        variable_length=True,
    )
    assert info["restore_mode"] == "variable_length_chunked"
    assert info["num_chunks"] == 2
    assert info["chunk_seconds"] == 1.0
    assert len(decoder.calls) == 2
    assert all(call["condition"][-1] == 24000 for call in decoder.calls)
    wav, sr = sf.read(str(out))
    assert sr == 24000
    assert len(wav) == native


def _valid_lengths_for_starts(starts, num_samples, chunk_samples):
    return [min(start + chunk_samples, num_samples) - start for start in starts]


def test_varlen_chunk_starts_keeps_configured_overlap():
    # docs/BUGS.md cases: chunk=100, overlap=10, hop=90.
    chunk, hop = 100, 90
    starts = _varlen_chunk_starts(101, chunk, hop)
    assert starts == [0, 90]
    assert _valid_lengths_for_starts(starts, 101, chunk) == [100, 11]
    assert min(starts[0] + chunk, 101) - starts[1] == 10

    starts = _varlen_chunk_starts(190, chunk, hop)
    assert starts == [0, 90]
    assert _valid_lengths_for_starts(starts, 190, chunk) == [100, 100]

    starts = _varlen_chunk_starts(191, chunk, hop)
    assert starts == [0, 90, 180]
    assert _valid_lengths_for_starts(starts, 191, chunk) == [100, 100, 11]
    assert max(_valid_lengths_for_starts(starts, 191, chunk)) <= chunk
    assert starts[-1] + _valid_lengths_for_starts(starts, 191, chunk)[-1] == 191


def test_fixed_chunk_starts_still_end_aligns():
    assert _chunk_starts(101, 100, 90) == [0, 1]
    assert _chunk_starts(190, 100, 90) == [0, 90]
    assert _chunk_starts(191, 100, 90) == [0, 90, 91]


@pytest.mark.parametrize("duration", [3.7, 10.0, 10.1, 21.1])
def test_oracle_and_dream_share_window_condition_and_token_capture(tmp_path, duration):
    import soundfile as sf
    from scripts.infer_urgent_gt_token_cfm_4npu import OracleTokens

    sr = 16000
    noisy = torch.linspace(-0.1, 0.1, round(sr * duration))
    path = tmp_path / 'noisy.wav'
    sf.write(path, noisy.numpy(), sr, subtype='FLOAT')
    tokenizer = _StubS3Tokenizer()
    decoders = [_StubSenseDecoder24(), _StubSenseDecoder24()]
    models = [_StubModel(), OracleTokens(tokenizer, noisy, len(noisy))]
    records = []
    for i, (model, decoder) in enumerate(zip(models, decoders)):
        backend = AudioBackend('s3_sense', tokenizer, decoder, 4096, 50.0)
        records.append(enhance_one_file(str(path), str(tmp_path / f'{i}.wav'),
            model=model, audio_backend=backend, source_sample_rate=sr,
            chunk_seconds=10.0, overlap_seconds=1.0, chunk_batch_size=1,
            steps=2, variable_length=True))
    assert decoders[0].calls == decoders[1].calls
    assert records[0]['token_chunks'] == records[1]['token_chunks']
    starts = _varlen_chunk_starts(len(noisy), 160000, 144000)
    assert [c['start_sample'] for c in records[0]['token_chunks']] == starts
    assert all(c['valid_samples'] <= 160000 for c in records[0]['token_chunks'])
    assert records[0]['output_samples'] == records[1]['output_samples']


def test_enhance_one_file_varlen_long_keeps_hop_near_cap(tmp_path):
    import soundfile as sf

    tokenizer = _StubS3Tokenizer()
    decoder = _StubSenseDecoder()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    sr = 24000
    cap_s, overlap_s, dur_s = 10.0, 1.0, 10.1
    native = int(round(dur_s * sr))
    cap = int(round(cap_s * sr))
    overlap = int(round(overlap_s * sr))
    hop = cap - overlap
    src = tmp_path / "just_over_cap.wav"
    out = tmp_path / "just_over_cap_out.wav"
    sf.write(str(src), torch.zeros(native).numpy(), sr)
    info = enhance_one_file(
        str(src),
        str(out),
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=sr,
        chunk_seconds=cap_s,
        overlap_seconds=overlap_s,
        chunk_batch_size=1,
        steps=1,
        variable_length=True,
    )
    starts = _varlen_chunk_starts(native, cap, hop)
    valids = _valid_lengths_for_starts(starts, native, cap)
    assert starts == [0, hop]
    assert valids == [cap, native - hop]
    assert native - hop == int(round(1.1 * sr))
    assert min(starts[0] + cap, native) - starts[1] == overlap
    assert all(v <= cap for v in valids)

    assert info["restore_mode"] == "variable_length_chunked"
    assert info["num_chunks"] == 2
    assert info["overlap_seconds"] == overlap_s
    assert len(decoder.calls) == 2
    assert decoder.calls[0]["valid_lengths"] == (cap,)
    assert decoder.calls[1]["valid_lengths"] == (native - hop,)
    assert decoder.calls[0]["code_lengths"] == (int(cap_s * 50),)
    assert decoder.calls[1]["code_lengths"] == (int(round((native - hop) / sr * 50)),)
    wav, out_sr = sf.read(str(out))
    assert out_sr == sr
    assert len(wav) == native


def test_fixed_length_chunked_still_end_aligns_near_cap():
    tokenizer = _StubS3Tokenizer()
    decoder = _StubSenseDecoder()
    backend = AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=4096,
        token_rate=50.0,
        legacy_codec=tokenizer,
    )
    native = 24240  # 1.01 s; cap 1.0 s / overlap 0.1 s → end-aligned last window
    restore_waveform_chunked(
        torch.zeros(native),
        audio_backend=backend,
        model=_StubModel(),
        source_sample_rate=24000,
        chunk_seconds=1.0,
        overlap_seconds=0.1,
        chunk_batch_size=1,
        steps=1,
        variable_length=False,
    )
    assert len(decoder.calls) == 2
    assert decoder.calls[0]["valid_lengths"] is None
    assert decoder.calls[1]["valid_lengths"] is None
    assert decoder.calls[0]["condition"][-1] == 24000
    assert decoder.calls[1]["condition"][-1] == 24000
