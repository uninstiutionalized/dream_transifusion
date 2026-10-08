from __future__ import annotations

from pathlib import Path

import torch
import pytest

from enhance_dream.s3tokenizer_target import (
    DEFAULT_S3_DOWNLOAD_ROOT,
    S3_V1_CODEBOOK_SIZE,
    S3_V1_TOKEN_RATE,
    S3TokenizerTarget,
)


class _FakeS3Model(torch.nn.Module):
    def __init__(self, codebook_size: int = 4096):
        super().__init__()
        self.codebook_size = codebook_size

    def quantize(self, mel: torch.Tensor, mel_lens: torch.Tensor):
        batch = mel.shape[0]
        lengths = torch.clamp(mel_lens.long() // 4, min=1)
        max_len = int(lengths.max().item())
        codes = torch.arange(max_len, device=mel.device).unsqueeze(0).repeat(batch, 1)
        codes = codes % self.codebook_size
        return codes, lengths


class _UnequalLengthModel(torch.nn.Module):
    def quantize(self, mel: torch.Tensor, mel_lens: torch.Tensor):
        del mel_lens
        batch = mel.shape[0]
        assert batch == 2
        codes = torch.zeros(batch, 10, dtype=torch.long, device=mel.device)
        lengths = torch.tensor([3, 7], dtype=torch.long, device=mel.device)
        return codes, lengths


def _patch_s3_mel(monkeypatch):
    import s3tokenizer

    def fake_log_mel(audio, n_mels=128, padding=0, device=None):
        del n_mels, padding
        audio = audio if audio.dim() == 1 else audio.reshape(-1)
        frames = max(1, int(audio.numel()) // 160)
        return torch.zeros(128, frames, device=device or audio.device)

    def fake_padding(mels):
        lengths = torch.tensor([m.shape[1] for m in mels], dtype=torch.int32)
        max_t = int(lengths.max().item())
        batch = torch.zeros(len(mels), 128, max_t)
        for i, mel in enumerate(mels):
            batch[i, :, : mel.shape[1]] = mel
        return batch, lengths

    monkeypatch.setattr(s3tokenizer, "log_mel_spectrogram", fake_log_mel)
    monkeypatch.setattr(s3tokenizer, "padding", fake_padding)


def test_s3_target_rejects_wrong_model_name():
    with pytest.raises(ValueError, match="Unsupported S3 model_name"):
        S3TokenizerTarget(model_name="speech_tokenizer_v2_25hz", model=_FakeS3Model(), device="cpu")


def test_s3_target_encode_equal_length_batch(monkeypatch):
    _patch_s3_mel(monkeypatch)
    target = S3TokenizerTarget(model=_FakeS3Model(), device="cpu", sample_rate=24000)
    wav = torch.zeros(2, 24000 * 3)
    codes = target.encode_wav(wav)

    assert codes.ndim == 2
    assert codes.shape[0] == 2
    assert int(codes.min()) >= 0
    assert int(codes.max()) < S3_V1_CODEBOOK_SIZE
    assert target.token_rate == S3_V1_TOKEN_RATE
    assert target.backend_name == "s3_sense"
    assert target.sample_rate == 24000
    assert target.encoder_sample_rate == 16000


def test_s3_target_rejects_unequal_lengths_by_default(monkeypatch):
    _patch_s3_mel(monkeypatch)
    target = S3TokenizerTarget(model=_UnequalLengthModel(), device="cpu", sample_rate=16000)
    wav = torch.zeros(2, 16000)

    with pytest.raises(ValueError, match="equal token lengths"):
        target.encode_wav(wav, sample_rate=16000, require_equal_lengths=True)

    codes, lengths = target.encode_wav_with_lengths(wav, sample_rate=16000)
    assert codes.shape == (2, 10)
    assert lengths.tolist() == [3, 7]


@pytest.mark.skipif(
    not Path(DEFAULT_S3_DOWNLOAD_ROOT).joinpath("speech_tokenizer_v1.onnx").is_file(),
    reason="local speech_tokenizer_v1.onnx not available",
)
def test_s3_target_real_model_smoke_cpu():
    target = S3TokenizerTarget(device="cpu", sample_rate=24000)
    wav = torch.zeros(1, 24000)  # 1 second silence @ 24 kHz
    codes = target.encode_wav(wav)
    assert codes.shape == (1, codes.shape[1])
    assert codes.shape[1] > 0
    assert int(codes.min()) >= 0
    assert int(codes.max()) < 4096


@pytest.mark.skipif(
    not Path(DEFAULT_S3_DOWNLOAD_ROOT).joinpath("speech_tokenizer_v1.onnx").is_file(),
    reason="local speech_tokenizer_v1.onnx not available",
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_s3_target_real_model_smoke_cuda():
    target = S3TokenizerTarget(device="cuda", sample_rate=24000)
    wav = torch.zeros(2, 24000 * 3, device="cpu")  # 3 s @ 24 kHz batch
    codes = target.encode_wav(wav)
    assert codes.device.type == "cuda"
    assert codes.shape[0] == 2
    assert codes.shape[1] > 0
    assert int(codes.min()) >= 0
    assert int(codes.max()) < 4096
    # ~50 token/s * 3s ≈ 150; allow a small tolerance around framing.
    assert 120 <= codes.shape[1] <= 180
