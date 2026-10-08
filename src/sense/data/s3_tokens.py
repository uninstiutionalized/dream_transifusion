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
            raise ValueError("SenSE requires speech_tokenizer_v1 (50 Hz, 4096 codes)")
        import s3tokenizer

        if download_root is not None and not Path(download_root).is_dir():
            raise FileNotFoundError(f"S3Tokenizer checkpoint directory not found: {download_root}")
        self.device = torch.device(device)
        self.model = s3tokenizer.load_model(model_name, download_root=None if download_root is None else str(download_root))
        self.model = self.model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self._resamplers: dict[int, torchaudio.transforms.Resample] = {}

    def _resample(self, waveform: torch.Tensor, source_sample_rate: int, device=None) -> torch.Tensor:
        device = self.device if device is None else torch.device(device)
        source_sample_rate = int(source_sample_rate)
        if source_sample_rate == self.encoder_sample_rate:
            return waveform
        if source_sample_rate not in self._resamplers:
            self._resamplers[source_sample_rate] = torchaudio.transforms.Resample(
                source_sample_rate, self.encoder_sample_rate
            ).to(device)
        return self._resamplers[source_sample_rate](waveform)

    @torch.inference_mode()
    def encode(
        self,
        waveform: torch.Tensor,
        valid_lengths: torch.Tensor | None = None,
        *,
        sample_rate: int | None = None,
        mel_device: torch.device | str | None = None,
    ):
        """Return padded codes and valid code lengths for ``waveform [B,T]``.

        ``sample_rate`` defaults to 24 kHz for compatibility with the CFM path,
        while the online SenSE LLM path passes 16 kHz explicitly.
        """
        import s3tokenizer

        mel_device = self.device if mel_device is None else torch.device(mel_device)
        waveform = waveform.to(mel_device, dtype=torch.float32)
        source_width = waveform.shape[-1]
        source_sample_rate = self.sample_rate if sample_rate is None else int(sample_rate)
        waveform = self._resample(waveform, source_sample_rate, mel_device)
        if valid_lengths is None:
            row_limits = torch.full((waveform.shape[0],), waveform.shape[-1], device=mel_device, dtype=torch.long)
        else:
            row_limits = (valid_lengths.to(mel_device).float() * waveform.shape[-1] / source_width).round().long()
            row_limits = row_limits.clamp(min=1, max=waveform.shape[-1])

        mels = [s3tokenizer.log_mel_spectrogram(row[: int(length)], device=mel_device) for row, length in zip(waveform, row_limits)]
        mel_batch, mel_lengths = s3tokenizer.padding(mels)
        codes, code_lengths = self.model.quantize(mel_batch.to(self.device), mel_lengths.to(self.device))
        codes, code_lengths = codes.long(), code_lengths.long()
        if codes.ndim != 2 or (codes < 0).any() or (codes >= self.codebook_size).any():
            raise ValueError("S3Tokenizer returned invalid codes")
        return codes, code_lengths
