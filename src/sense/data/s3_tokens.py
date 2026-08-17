from __future__ import annotations

from pathlib import Path

import torch
import torchaudio


class S3TokenizerEncoder:
    """Frozen S3Tokenizer-v1 encoder for online clean-speech targets."""

    sample_rate = 24_000
    encoder_sample_rate = 16_000
    token_rate = 50.0
    codebook_size = 4096

    def __init__(self, model_name: str, download_root: str | Path | None, device: torch.device | str):
        if model_name != "speech_tokenizer_v1":
            raise ValueError("SenSE CFM requires speech_tokenizer_v1 (50 Hz, 4096 codes)")
        import s3tokenizer

        if download_root is not None and not Path(download_root).is_dir():
            raise FileNotFoundError(f"S3Tokenizer checkpoint directory not found: {download_root}")
        self.device = torch.device(device)
        self.model = s3tokenizer.load_model(model_name, download_root=None if download_root is None else str(download_root))
        self.model = self.model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.resampler = torchaudio.transforms.Resample(self.sample_rate, self.encoder_sample_rate).to(self.device)

    @torch.inference_mode()
    def encode(self, waveform: torch.Tensor, valid_lengths: torch.Tensor | None = None):
        """Return padded codes and valid code lengths for ``waveform [B,T]`` at 24 kHz."""
        import s3tokenizer

        waveform = waveform.to(self.device, dtype=torch.float32)
        source_width = waveform.shape[-1]
        waveform = self.resampler(waveform)
        if valid_lengths is None:
            row_limits = torch.full((waveform.shape[0],), waveform.shape[-1], device=self.device, dtype=torch.long)
        else:
            row_limits = (valid_lengths.to(self.device).float() * waveform.shape[-1] / source_width).round().long()
            row_limits = row_limits.clamp(min=1, max=waveform.shape[-1])

        mels = [s3tokenizer.log_mel_spectrogram(row[: int(length)], device=self.device) for row, length in zip(waveform, row_limits)]
        mel_batch, mel_lengths = s3tokenizer.padding(mels)
        codes, code_lengths = self.model.quantize(mel_batch.to(self.device), mel_lengths.to(self.device))
        codes, code_lengths = codes.long(), code_lengths.long()
        if codes.ndim != 2 or (codes < 0).any() or (codes >= self.codebook_size).any():
            raise ValueError("S3Tokenizer returned invalid codes")
        return codes, code_lengths
