from __future__ import annotations

import torch

from sense.data.s3_tokens import S3TokenizerEncoder


class EnhancementBatchProcessor:
    """Turn online clean/degraded waveforms into SenSE CFM training tensors."""

    def __init__(self, model_name: str, download_root: str | None, device: torch.device | str):
        self.s3 = S3TokenizerEncoder(model_name, download_root, device)

    @staticmethod
    def _mono(waveform: torch.Tensor, device: torch.device) -> torch.Tensor:
        if waveform.ndim == 3:
            waveform = waveform.mean(1)
        if waveform.ndim != 2:
            raise ValueError(f"Expected [B,C,T] or [B,T], got {tuple(waveform.shape)}")
        return waveform.to(device=device, dtype=torch.float32, non_blocking=True)

    @torch.no_grad()
    def __call__(self, batch, model, device):
        clean = self._mono(batch["clean"], device)
        degraded = self._mono(batch["degraded"], device)
        valid = batch["valid_lengths"].to(device=device, dtype=torch.long)
        codes, code_lengths = self.s3.encode(clean, valid)
        positions = torch.arange(codes.shape[1], device=codes.device).unsqueeze(0)
        codes = codes.masked_fill(positions >= code_lengths.unsqueeze(1), -1)

        clean_mel = model.mel_spec(clean).permute(0, 2, 1)
        noisy_mel = model.mel_spec(degraded).permute(0, 2, 1)
        mel_lengths = (valid.float() * clean_mel.shape[1] / clean.shape[-1]).round().long()
        mel_lengths = mel_lengths.clamp(min=1, max=clean_mel.shape[1])
        return clean_mel, noisy_mel, mel_lengths, codes, code_lengths
