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
    resolve_audio_backend,
    restore_waveform_chunks,
)


class _StubCodec:
    def __init__(self):
        self.sample_rate = 24000
        self.device = torch.device("cpu")
        self.decode_calls = []

    def encode_wav(self, wav: torch.Tensor) -> torch.LongTensor:
        # ~75 token/s * duration
        frames = max(1, int(wav.shape[-1] / 24000 * 75))
        return torch.zeros(wav.shape[0], frames, dtype=torch.long)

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


class _StubSenseDecoder:
    backend_name = "s3_sense"
    sample_rate = 24000
    device = torch.device("cpu")

    def __init__(self):
        self.calls = []

    def decode_to_wav(self, codes, *, condition_wav=None, condition_sample_rate=None):
        self.calls.append(
            {
                "codes": tuple(codes.shape),
                "condition": None if condition_wav is None else tuple(condition_wav.shape),
                "sr": condition_sample_rate,
            }
        )
        if condition_wav is None:
            raise ValueError("condition_wav required")
        return torch.zeros(codes.shape[0], condition_wav.shape[-1])


class _StubModel:
    device = torch.device("cpu")
    mask_token_id = 4096
    is_audio_only = True

    def eval(self):
        return self

    def encode_condition(self, wav, sample_rate, target_len):
        del sample_rate
        return torch.zeros(wav.shape[0], target_len, 8)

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
