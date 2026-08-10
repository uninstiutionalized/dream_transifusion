from __future__ import annotations

from types import SimpleNamespace

import torch
import pytest

from enhance_dream.audio_backend import (
    DEFAULT_AUDIO_BACKEND,
    WAVTOKENIZER_TOKEN_RATE,
    AudioBackend,
    WavTokenizerDecoderAdapter,
    WavTokenizerTargetAdapter,
    build_audio_backend,
)


class _StubCodec:
    def __init__(self):
        self.sample_rate = 24000
        self.device = torch.device("cpu")
        self.calls = []

    def encode_wav(self, wav: torch.Tensor) -> torch.LongTensor:
        self.calls.append(("encode", tuple(wav.shape)))
        return torch.zeros((wav.shape[0], 3), dtype=torch.long)

    def decode_codes(self, codes: torch.LongTensor) -> torch.Tensor:
        self.calls.append(("decode", tuple(codes.shape)))
        return torch.zeros((codes.shape[0], 16), dtype=torch.float32)


def test_wavtokenizer_adapters_delegate_to_codec():
    codec = _StubCodec()
    tokenizer = WavTokenizerTargetAdapter(codec, codebook_size=4096, token_rate=75.0)
    decoder = WavTokenizerDecoderAdapter(codec)

    codes = tokenizer.encode_wav(torch.zeros(2, 32))
    wav = decoder.decode_to_wav(codes, condition_wav=torch.zeros(2, 32))

    assert codes.shape == (2, 3)
    assert wav.shape == (2, 16)
    assert tokenizer.backend_name == "wavtokenizer"
    assert decoder.backend_name == "wavtokenizer"
    assert tokenizer.token_rate == WAVTOKENIZER_TOKEN_RATE
    assert codec.calls == [("encode", (2, 32)), ("decode", (2, 3))]


def test_audio_backend_metadata():
    codec = _StubCodec()
    backend = AudioBackend(
        name="wavtokenizer",
        tokenizer=WavTokenizerTargetAdapter(codec),
        decoder=WavTokenizerDecoderAdapter(codec),
        codebook_size=4096,
        token_rate=75.0,
        legacy_codec=codec,
    )
    meta = backend.metadata()
    assert meta["audio_backend"] == "wavtokenizer"
    assert meta["tokenizer_type"] == "wavtokenizer"
    assert meta["decoder_type"] == "wavtokenizer"
    assert meta["codebook_size"] == 4096
    assert meta["token_rate"] == 75.0
    assert backend.legacy_codec is codec


def test_build_audio_backend_rejects_unknown():
    args = SimpleNamespace(audio_backend="bogus")
    with pytest.raises(ValueError, match="Unknown audio_backend"):
        build_audio_backend(args)


def test_build_s3_tokenizer_target_helper(monkeypatch):
    from enhance_dream.audio_backend import build_s3_tokenizer_target
    from enhance_dream.s3tokenizer_target import S3TokenizerTarget

    class _Fake:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.backend_name = "s3_sense"
            self.sample_rate = kwargs.get("sample_rate", 24000)
            self.codebook_size = kwargs.get("codebook_size", 4096)
            self.token_rate = kwargs.get("token_rate", 50.0)
            self.device = torch.device("cpu")

        def encode_wav(self, wav):
            return torch.zeros((wav.shape[0], 4), dtype=torch.long)

    monkeypatch.setattr(
        "enhance_dream.s3tokenizer_target.S3TokenizerTarget",
        _Fake,
    )
    args = SimpleNamespace(
        device="cpu",
        s3tokenizer_download_root="/tmp",
        s3tokenizer_model_name="speech_tokenizer_v1",
        audio_codebook_size=4096,
        sample_rate=24000,
    )
    target = build_s3_tokenizer_target(args)
    assert isinstance(target, _Fake)
    assert target.backend_name == "s3_sense"
    assert target.kwargs["model_name"] == "speech_tokenizer_v1"
    assert target.kwargs["download_root"] == "/tmp"
    assert target.encode_wav(torch.zeros(1, 8)).shape == (1, 4)
    # Keep Protocol import referenced for readability / future typing checks.
    assert issubclass(S3TokenizerTarget, object)


def test_default_audio_backend_name():
    assert DEFAULT_AUDIO_BACKEND == "wavtokenizer"
