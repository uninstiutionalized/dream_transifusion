from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
import pytest

from enhance_dream.sense_flow_decoder import (
    DEFAULT_FM_CONFIG,
    DEFAULT_SENSE_SRC,
    SENSE_CFM_TEXT_PAD_ID,
    SenseFlowDecoder,
    _cfm_text_tokens,
    _masked_rms,
)


class _FakeMelSpec(torch.nn.Module):
    def __init__(self, n_mel: int = 100, hop: int = 256):
        super().__init__()
        self.n_mel = n_mel
        self.hop = hop

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # [B, T] → [B, n_mel, frames]
        frames = max(1, wav.shape[-1] // self.hop)
        return torch.zeros(wav.shape[0], self.n_mel, frames, device=wav.device)


class _FakeCFM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.last_kwargs = None
        self.calls: list[dict] = []
        self.register_buffer("dummy", torch.tensor(0.0))

    def sample(self, **kwargs):
        stored = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()}
        self.last_kwargs = stored
        self.calls.append(stored)
        b, n, d = kwargs["cond"].shape
        generated = torch.zeros(b, n, d, device=kwargs["cond"].device)
        return generated, None


class _ConstVocoder(torch.nn.Module):
    """Emit a constant-amplitude wave whose length tracks the vocoded frame count."""

    def __init__(self, hop: int = 256, amplitude: float = 0.25):
        super().__init__()
        self.hop = hop
        self.amplitude = amplitude

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (mel.shape[0], mel.shape[-1] * self.hop),
            self.amplitude,
            device=mel.device,
            dtype=torch.float32,
        )


class _FakeVocoder(torch.nn.Module):
    def __init__(self, hop: int = 256):
        super().__init__()
        self.hop = hop

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel [B, n_mel, frames] → [B, frames * hop]
        return torch.zeros(mel.shape[0], mel.shape[-1] * self.hop)


def _mel_cfg(hop: int = 256, sr: int = 24000):
    return SimpleNamespace(
        n_fft=1024,
        hop_length=hop,
        win_length=1024,
        n_mel_channels=100,
        target_sample_rate=sr,
        mel_spec_type="bigvgan",
    )


def _make_decoder(**kwargs) -> SenseFlowDecoder:
    hop = 256
    defaults = dict(
        fm_model=_FakeCFM(),
        vocoder=_FakeVocoder(hop=hop),
        mel_spec=_FakeMelSpec(hop=hop),
        mel_spec_cfg=_mel_cfg(hop=hop),
        device="cpu",
        sample_rate=24000,
        match_rms=False,
        seed=0,
    )
    defaults.update(kwargs)
    return SenseFlowDecoder(**defaults)


def test_decode_requires_condition_wav():
    decoder = _make_decoder()
    with pytest.raises(ValueError, match="condition_wav"):
        decoder.decode_to_wav(torch.zeros(1, 10, dtype=torch.long))


def test_decode_oracle_no_ref_kwargs():
    decoder = _make_decoder()
    codes = torch.arange(20, dtype=torch.long).unsqueeze(0)
    noisy = torch.randn(1, 24000)
    wave = decoder.decode_to_wav(codes, condition_wav=noisy)

    assert wave.ndim == 2
    assert wave.shape[0] == 1
    assert wave.shape[1] > 0

    kw = decoder.fm_model.last_kwargs
    assert kw["no_ref_audio"] is True
    assert kw["no_noisy_audio"] is False
    assert kw["no_token"] is False
    assert kw["steps"] == 8
    assert kw["cfg_strength"] == 0.5
    assert kw["cfg_null_mode"] == "token_and_noisy"
    assert kw["sway_sampling_coef"] == -1.0
    assert kw["seed"] == 0
    assert torch.equal(kw["text"], codes)
    assert kw["cond"].shape == kw["cond_noisy"].shape
    assert int(kw["lens"][0]) == 0
    assert int(kw["duration"][0]) == kw["cond"].shape[1]


def test_decode_passes_cfg_null_mode_token_only():
    decoder = _make_decoder(cfg_null_mode="token_only")
    codes = torch.arange(10, dtype=torch.long).unsqueeze(0)
    noisy = torch.randn(1, 24000)
    decoder.decode_to_wav(codes, condition_wav=noisy)
    assert decoder.fm_model.last_kwargs["cfg_null_mode"] == "token_only"


def test_decode_rejects_unknown_cfg_null_mode():
    with pytest.raises(ValueError, match="cfg_null_mode"):
        _make_decoder(cfg_null_mode="drop_everything")


def test_decode_batch_and_rms_match():
    decoder = _make_decoder(match_rms=True)
    codes = torch.zeros(2, 15, dtype=torch.long)
    noisy = torch.ones(2, 24000) * 0.5
    wave = decoder.decode_to_wav(codes, condition_wav=noisy)
    assert wave.shape[0] == 2
    # Fake vocoder returns zeros → after RMS match still finite.
    assert torch.isfinite(wave).all()


def test_decode_rejects_sample_rate_mismatch():
    with pytest.raises(ValueError, match="sample_rate"):
        SenseFlowDecoder(
            fm_model=_FakeCFM(),
            vocoder=_FakeVocoder(),
            mel_spec=_FakeMelSpec(),
            mel_spec_cfg=_mel_cfg(sr=24000),
            device="cpu",
            sample_rate=16000,
        )


def test_build_sense_flow_decoder_helper(monkeypatch):
    from enhance_dream.audio_backend import build_sense_flow_decoder

    captured = {}

    class _FakeDecoder:
        backend_name = "s3_sense"

        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.sample_rate = kwargs.get("sample_rate", 24000)
            self.device = torch.device("cpu")

        def decode_to_wav(self, codes, *, condition_wav=None, condition_sample_rate=None):
            del condition_sample_rate
            assert condition_wav is not None
            return torch.zeros(codes.shape[0], 8)

    monkeypatch.setattr(
        "enhance_dream.sense_flow_decoder.SenseFlowDecoder",
        _FakeDecoder,
    )
    args = SimpleNamespace(
        device="cpu",
        sense_root="/tmp/sense",
        sense_fm_config="/tmp/cfg.yaml",
        sense_fm_ckpt="/tmp/ckpt.safetensors",
        sense_vocoder_path="/tmp/bigvgan",
        sample_rate=24000,
        sense_nfe_step=4,
        sense_cfg_strength=0.25,
        sense_cfg_null_mode="token_only",
        sense_sway_sampling_coef=-0.5,
        sense_seed=7,
        sense_match_rms=False,
    )
    decoder = build_sense_flow_decoder(args)
    assert isinstance(decoder, _FakeDecoder)
    assert captured["nfe_step"] == 4
    assert captured["cfg_strength"] == 0.25
    assert captured["cfg_null_mode"] == "token_only"
    assert captured["seed"] == 7
    assert captured["match_rms"] is False


def test_build_audio_backend_s3_sense(monkeypatch):
    from enhance_dream.audio_backend import build_audio_backend

    class _Tok:
        backend_name = "s3_sense"
        codebook_size = 4096
        token_rate = 50.0
        sample_rate = 24000
        device = torch.device("cpu")

        def encode_wav(self, wav):
            return torch.zeros(wav.shape[0], 4, dtype=torch.long)

    class _Dec:
        backend_name = "s3_sense"
        sample_rate = 24000
        device = torch.device("cpu")

        def decode_to_wav(self, codes, *, condition_wav=None, condition_sample_rate=None):
            del condition_sample_rate
            assert condition_wav is not None
            return torch.zeros(codes.shape[0], 16)

    monkeypatch.setattr(
        "enhance_dream.audio_backend.build_s3_tokenizer_target",
        lambda args: _Tok(),
    )
    monkeypatch.setattr(
        "enhance_dream.audio_backend.build_sense_flow_decoder",
        lambda args: _Dec(),
    )
    args = SimpleNamespace(audio_backend="s3_sense", device="cpu")
    backend = build_audio_backend(args)
    assert backend.name == "s3_sense"
    assert backend.legacy_codec is backend.tokenizer
    meta = backend.metadata()
    assert meta["tokenizer_type"] == "s3_sense"
    assert meta["decoder_type"] == "s3_sense"
    assert meta["token_rate"] == 50.0


def test_s3_sense_train_skips_decoder(monkeypatch):
    from enhance_dream.audio_backend import UnloadedWaveformDecoder, build_s3_sense_backend

    class _Tok:
        backend_name = "s3_sense"
        sample_rate = 24000
        codebook_size = 4096
        token_rate = 50.0
        device = torch.device("cpu")

        def encode_wav(self, wav):
            return torch.zeros(wav.shape[0], 4, dtype=torch.long)

    monkeypatch.setattr(
        "enhance_dream.audio_backend.build_s3_tokenizer_target",
        lambda args: _Tok(),
    )

    def _should_not_load(args):
        raise AssertionError("decoder should not load when sense_load_decoder=False")

    monkeypatch.setattr(
        "enhance_dream.audio_backend.build_sense_flow_decoder",
        _should_not_load,
    )
    args = SimpleNamespace(
        audio_backend="s3_sense",
        sense_load_decoder=False,
        audio_codebook_size=4096,
        audio_token_rate=50.0,
        device="cpu",
    )
    backend = build_s3_sense_backend(args)
    assert isinstance(backend.decoder, UnloadedWaveformDecoder)
    with pytest.raises(RuntimeError, match="was not loaded"):
        backend.decoder.decode_to_wav(torch.zeros(1, 4, dtype=torch.long))


def test_assert_compatible_audio_backend():
    from enhance_dream.audio_backend import assert_compatible_audio_backend

    wav = {"audio_backend": "wavtokenizer", "token_rate": 75.0, "codebook_size": 4096, "tokenizer_type": "wavtokenizer"}
    s3 = {"audio_backend": "s3_sense", "token_rate": 50.0, "codebook_size": 4096, "tokenizer_type": "s3_sense"}
    assert_compatible_audio_backend(wav, wav)
    # legacy checkpoint without audio_backend key is treated as wavtokenizer
    assert_compatible_audio_backend({"audio_codebook_size": 4096}, wav)
    with pytest.raises(ValueError, match="Incompatible audio backend"):
        assert_compatible_audio_backend(wav, s3)


@pytest.mark.skipif(
    not Path(
        "/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE/SenSE_Base/SenSE_CFM.safetensors"
    ).is_file(),
    reason="SenSE CFM checkpoint not available",
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    __import__("os").environ.get("RUN_SENSE_SMOKE", "") != "1",
    reason="set RUN_SENSE_SMOKE=1 to run real CFM+BigVGAN smoke",
)
def test_sense_flow_decoder_real_cuda_smoke():
    from enhance_dream.sense_flow_decoder import SenseFlowDecoder

    decoder = SenseFlowDecoder(device="cuda", nfe_step=2, match_rms=True)
    codes = torch.randint(0, 4096, (1, 50))
    noisy = torch.randn(1, 24000) * 0.05
    wav = decoder.decode_to_wav(codes, condition_wav=noisy)
    assert wav.ndim == 2
    assert wav.shape[0] == 1
    assert wav.shape[1] > 1000
    assert torch.isfinite(wav).all()


def test_vendored_sense_source_layout():
    assert (DEFAULT_SENSE_SRC / "model" / "cfm.py").is_file()
    assert (DEFAULT_SENSE_SRC / "model" / "backbones" / "dit.py").is_file()
    assert (DEFAULT_SENSE_SRC / "model" / "modules.py").is_file()
    assert (DEFAULT_SENSE_SRC / "model" / "vocoder" / "BigVGAN" / "bigvgan.py").is_file()
    assert DEFAULT_FM_CONFIG.is_file()
    # Weights must not live in the vendored tree.
    leftover = list(DEFAULT_SENSE_SRC.rglob("*.safetensors")) + list(DEFAULT_SENSE_SRC.rglob("*.pt"))
    leftover += list(DEFAULT_SENSE_SRC.rglob("*.onnx"))
    assert leftover == []


def test_masked_rms_ignores_zero_padding():
    amp = 0.4
    short, long = 12000, 240000  # 0.5 s vs 10 s at 24 kHz
    padded = torch.zeros(1, long)
    padded[0, :short] = amp
    unmasked = float(torch.sqrt(torch.mean(padded.square())))
    masked = float(_masked_rms(padded, torch.tensor([short])))
    assert abs(unmasked - amp * (short / long) ** 0.5) < 1e-5
    assert abs(masked - amp) < 1e-5


def test_cfm_text_keeps_code_zero_and_pads_minus_one():
    codes = torch.tensor([[0, 7, 0, 3, 3], [1, 2, 3, 4, 5]], dtype=torch.long)
    text = _cfm_text_tokens(codes, torch.tensor([3, 5]))
    assert torch.equal(text[0, :3], codes[0, :3])
    assert torch.equal(text[0, 3:], torch.full((2,), SENSE_CFM_TEXT_PAD_ID))
    assert torch.equal(text[1], codes[1])


def test_cfm_sample_text_padding_is_minus_one():
    decoder = _make_decoder()
    codes = torch.tensor([[0, 7, 0, 9, 9]], dtype=torch.long)
    noisy = torch.ones(1, 24000) * 0.2
    decoder.decode_to_wav(
        codes,
        condition_wav=noisy,
        valid_lengths=torch.tensor([24000]),
        code_lengths=torch.tensor([3]),
    )
    text = decoder.fm_model.last_kwargs["text"]
    assert torch.equal(text[0, :3], torch.tensor([0, 7, 0]))
    assert torch.equal(text[0, 3:], torch.tensor([SENSE_CFM_TEXT_PAD_ID, SENSE_CFM_TEXT_PAD_ID]))


def test_mixed_batch_cfm_uses_valid_duration_not_padded_width():
    decoder = _make_decoder()
    hop = 256
    short_t, long_t = 12000, 24000
    codes = torch.tensor([[0, 1, 2, 0, 0], [3, 4, 5, 6, 7]], dtype=torch.long)
    cond = torch.zeros(2, long_t)
    cond[0, :short_t] = 0.3
    cond[1] = 0.3
    decoder.decode_to_wav(
        codes,
        condition_wav=cond,
        valid_lengths=torch.tensor([short_t, long_t]),
        code_lengths=torch.tensor([3, 5]),
    )
    calls = decoder.fm_model.calls
    assert len(calls) == 2
    expected_short_frames = max(1, short_t // hop)
    expected_long_frames = max(1, long_t // hop)
    assert calls[0]["cond"].shape[1] == expected_short_frames
    assert int(calls[0]["duration"][0]) == expected_short_frames
    assert torch.equal(calls[0]["text"][0, :3], torch.tensor([0, 1, 2]))
    assert torch.equal(calls[0]["text"][0, 3:], torch.full((2,), SENSE_CFM_TEXT_PAD_ID))
    assert calls[1]["cond"].shape[1] == expected_long_frames
    assert int(calls[1]["duration"][0]) == expected_long_frames
    single = _make_decoder()
    single.decode_to_wav(
        codes[:1, :3],
        condition_wav=cond[:1, :short_t],
        valid_lengths=torch.tensor([short_t]),
        code_lengths=torch.tensor([3]),
    )
    assert single.fm_model.last_kwargs["cond"].shape[1] == expected_short_frames
    assert int(single.fm_model.last_kwargs["duration"][0]) == expected_short_frames


def test_match_rms_batch_matches_single_valid_prefix():
    hop = 256
    decoder_kwargs = dict(vocoder=_ConstVocoder(hop=hop, amplitude=0.25), match_rms=True)
    short_t, long_t = 12000, 24000
    amp = 0.4
    short_wav = torch.ones(1, short_t) * amp
    batched = torch.zeros(2, long_t)
    batched[0, :short_t] = amp
    batched[1] = amp
    codes_short = torch.zeros(1, 3, dtype=torch.long)
    codes_batch = torch.zeros(2, 5, dtype=torch.long)

    single = _make_decoder(**decoder_kwargs)
    batch = _make_decoder(**decoder_kwargs)
    out_single = single.decode_to_wav(
        codes_short,
        condition_wav=short_wav,
        valid_lengths=torch.tensor([short_t]),
        code_lengths=torch.tensor([3]),
    )
    out_batch = batch.decode_to_wav(
        codes_batch,
        condition_wav=batched,
        valid_lengths=torch.tensor([short_t, long_t]),
        code_lengths=torch.tensor([3, 5]),
    )
    n = min(out_single.shape[-1], int(short_t))
    single_rms = float(_masked_rms(out_single[:, :n], torch.tensor([n])))
    batch_rms = float(_masked_rms(out_batch[:1, :n], torch.tensor([n])))
    assert abs(single_rms - batch_rms) < 1e-5
    assert abs(single_rms - amp) < 1e-4


def test_match_rms_uses_clean_condition_valid_region():
    hop = 256
    decoder = _make_decoder(vocoder=_ConstVocoder(hop=hop, amplitude=1.0), match_rms=True)
    short_t, long_t = 12000, 24000
    clean_amp = 0.8
    clean = torch.zeros(2, long_t)
    clean[0, :short_t] = clean_amp
    clean[1] = clean_amp
    out = decoder.decode_to_wav(
        torch.zeros(2, 4, dtype=torch.long),
        condition_wav=clean,
        valid_lengths=torch.tensor([short_t, long_t]),
        code_lengths=torch.tensor([2, 4]),
    )
    n = max(1, short_t // hop) * hop
    short_rms = float(_masked_rms(out[:1, :n], torch.tensor([n])))
    assert abs(short_rms - clean_amp) < 1e-4
    # Unmasked RMS of the padded row would be pulled down by the zeros.
    unmasked = float(torch.sqrt(torch.mean(out[0].square()).clamp_min(1e-12)))
    assert short_rms > unmasked + 0.05


def test_resampled_valid_lengths_used_for_target_rms():
    hop = 256
    decoder_kwargs = dict(vocoder=_ConstVocoder(hop=hop, amplitude=1.0), match_rms=True)
    src_sr = 16000
    short_src, long_src = 8000, 16000
    amp = 0.5
    short = torch.ones(1, short_src) * amp
    batched = torch.zeros(2, long_src)
    batched[0, :short_src] = amp
    batched[1] = amp
    single = _make_decoder(**decoder_kwargs)
    batch = _make_decoder(**decoder_kwargs)
    out_single = single.decode_to_wav(
        torch.zeros(1, 2, dtype=torch.long),
        condition_wav=short,
        condition_sample_rate=src_sr,
        valid_lengths=torch.tensor([short_src]),
    )
    out_batch = batch.decode_to_wav(
        torch.zeros(2, 4, dtype=torch.long),
        condition_wav=batched,
        condition_sample_rate=src_sr,
        valid_lengths=torch.tensor([short_src, long_src]),
    )
    n = out_single.shape[-1]
    assert abs(
        float(_masked_rms(out_single, torch.tensor([n])))
        - float(_masked_rms(out_batch[:1, :n], torch.tensor([n])))
    ) < 2e-2
    assert abs(float(_masked_rms(out_single, torch.tensor([n]))) - amp) < 2e-2


def test_sense_cfm_sample_source_honors_duration_tensor():
    src = DEFAULT_SENSE_SRC / "model" / "cfm.py"
    if not src.is_file():
        pytest.skip(f"Vendored SenSE cfm.py not found at {src}")
    text = src.read_text()
    assert "inferred_duration = cond_seq_len + noisy_cond_seq_len" in text
    assert "\n        duration = cond_seq_len + noisy_cond_seq_len" not in text
    assert "if torch.is_tensor(duration):" in text


def test_cfm_cfg_null_mode_drop_flags():
    """token_only null keeps noisy; token_and_noisy null drops both."""
    from enhance_dream.sense_flow_decoder import _bootstrap_sense_inference_modules

    _bootstrap_sense_inference_modules()
    from sense.model.cfm import CFM

    class _StubMel(torch.nn.Module):
        n_mel_channels = 4

        def __init__(self):
            super().__init__()
            self.register_parameter("dummy", torch.nn.Parameter(torch.zeros(1)))

        def forward(self, wav: torch.Tensor) -> torch.Tensor:
            raise AssertionError("sample() should receive mel tensors, not raw wav")

    class _StubTx(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dim = 4
            self.calls: list[dict[str, bool]] = []
            self.register_parameter("dummy", torch.nn.Parameter(torch.zeros(1)))

        def forward(self, **kwargs):
            self.calls.append(
                {
                    "drop_text": bool(kwargs["drop_text"]),
                    "drop_noisy_audio_cond": bool(kwargs["drop_noisy_audio_cond"]),
                    "drop_audio_cond": bool(kwargs["drop_audio_cond"]),
                }
            )
            return torch.zeros_like(kwargs["x"])

        def clear_cache(self):
            return None

    def _run(mode: str) -> list[dict[str, bool]]:
        tx = _StubTx()
        cfm = CFM(
            transformer=tx,
            mel_spec_module=_StubMel(),
            num_channels=4,
            odeint_kwargs=dict(method="euler"),
        )
        cond = torch.zeros(1, 8, 4)
        text = torch.zeros(1, 8, dtype=torch.long)
        cfm.sample(
            cond=cond,
            cond_noisy=cond.clone(),
            text=text,
            duration=8,
            lens=torch.zeros(1, dtype=torch.long),
            steps=1,
            cfg_strength=1.0,
            no_ref_audio=True,
            no_noisy_audio=False,
            no_token=False,
            cfg_null_mode=mode,
            seed=0,
        )
        return tx.calls

    both = _run("token_and_noisy")
    assert len(both) >= 2
    # ODE step: conditioned pred, then null
    assert both[0] == {
        "drop_text": False,
        "drop_noisy_audio_cond": False,
        "drop_audio_cond": False,
    }
    assert both[1] == {
        "drop_text": True,
        "drop_noisy_audio_cond": True,
        "drop_audio_cond": True,
    }

    token_only = _run("token_only")
    assert len(token_only) >= 2
    assert token_only[0] == {
        "drop_text": False,
        "drop_noisy_audio_cond": False,
        "drop_audio_cond": False,
    }
    assert token_only[1] == {
        "drop_text": True,
        "drop_noisy_audio_cond": False,
        "drop_audio_cond": True,
    }

    with pytest.raises(ValueError, match="cfg_null_mode"):
        _run("bogus")
