from __future__ import annotations

import torch

from sense.data.s3_tokens import S3TokenizerEncoder
from sense.model.modules import MelSpec


class LLMOnlineBatchProcessor:
    """Convert Dream-GSR waveform pairs into SenSE LLM inputs and clean S3 targets."""

    def __init__(
        self,
        model_name: str,
        download_root: str | None,
        device: torch.device | str,
        *,
        sample_rate: int = 16_000,
        token_eos: int = 4098,
        mel_spec_module=None,
        s3_encoder=None,
    ):
        self.sample_rate = int(sample_rate)
        self.token_eos = int(token_eos)
        self.s3 = s3_encoder or S3TokenizerEncoder(model_name, download_root, device)
        self.mel_spec = mel_spec_module or MelSpec(
            n_fft=400,
            hop_length=160,
            win_length=400,
            n_mel_channels=80,
            target_sample_rate=self.sample_rate,
            mel_spec_type="whisper",
        )
        self.hop_length = 160

    @staticmethod
    def _mono(waveform: torch.Tensor, device: torch.device | str) -> torch.Tensor:
        if waveform.ndim == 3:
            waveform = waveform.mean(1)
        if waveform.ndim != 2:
            raise ValueError(f"Expected [B,C,T] or [B,T], got {tuple(waveform.shape)}")
        return waveform.to(device=device, dtype=torch.float32, non_blocking=True)

    def _append_eos(self, codes: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        target_lengths = lengths.long() + 1
        targets = torch.full(
            (codes.shape[0], int(target_lengths.max().item())),
            -1,
            dtype=torch.long,
            device=codes.device,
        )
        for row, length in enumerate(lengths.tolist()):
            targets[row, :length] = codes[row, :length]
            targets[row, length] = self.token_eos
        return targets, target_lengths

    @torch.no_grad()
    def __call__(self, batch, model, device):
        clean = self._mono(batch["clean"], device)
        degraded = self._mono(batch["degraded"], device)
        valid = batch["valid_lengths"].to(device=device, dtype=torch.long)
        codes, code_lengths = self.s3.encode(clean, valid, sample_rate=self.sample_rate)
        targets, target_lengths = self._append_eos(codes, code_lengths)

        noisy_mel = self.mel_spec(degraded).permute(0, 2, 1)
        mel_lengths = torch.div(valid + self.hop_length - 1, self.hop_length, rounding_mode="floor")
        mel_lengths = mel_lengths.clamp(min=1, max=noisy_mel.shape[1])
        return noisy_mel, mel_lengths, targets, target_lengths, degraded, valid
