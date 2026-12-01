"""LongCat Audio Codec semantic-token target for Dream training.

LongCat's semantic stream is a single 8192-entry codebook at 16 kHz and
approximately 16.67 frames/second (one frame every 60 ms).  The codec is
frozen here: Dream learns to predict these labels from the degraded audio and
text/Whisper conditions.  The acoustic LongCat codebooks are intentionally not
used by this backend.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch
import torchaudio


LONGCAT_SAMPLE_RATE = 16000
LONGCAT_CODEBOOK_SIZE = 8192
LONGCAT_TOKEN_RATE = 1000.0 / 60.0
DEFAULT_LONGCAT_ROOT = "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec"


def _as_bt(wav: torch.Tensor) -> torch.Tensor:
    if wav.ndim == 1:
        return wav.unsqueeze(0)
    if wav.ndim == 2:
        return wav
    if wav.ndim == 3 and wav.shape[1] == 1:
        return wav[:, 0, :]
    if wav.ndim == 3:
        return wav.mean(dim=1)
    raise ValueError(f"Expected waveform [T], [B,T], or [B,C,T], got {tuple(wav.shape)}")


class LongCatSemanticTarget:
    """Frozen LongCat semantic encoder with the project target-token API."""

    backend_name = "longcat_semantic"
    sample_rate = LONGCAT_SAMPLE_RATE
    codebook_size = LONGCAT_CODEBOOK_SIZE
    token_rate = LONGCAT_TOKEN_RATE

    def __init__(
        self,
        *,
        root: str | os.PathLike[str] = DEFAULT_LONGCAT_ROOT,
        encoder_config: str | os.PathLike[str] | None = None,
        encoder_ckpt: str | os.PathLike[str] | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.device = torch.device(device)
        config_path = Path(encoder_config or self.root / "configs" / "LongCatAudioCodec_encoder.yaml")
        ckpt_path = Path(encoder_ckpt or self.root / "ckpts" / "LongCatAudioCodec_encoder.pt")
        if not config_path.exists():
            raise FileNotFoundError(f"LongCat encoder config not found: {config_path}")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"LongCat encoder checkpoint not found: {ckpt_path}")

        # LongCat's semantic tokenizer resolves its CMVN and model YAML paths
        # relative to the LongCat repository. Keep that dependency local to
        # construction, then restore the caller's working directory.
        root_text = str(self.root)
        if root_text not in sys.path:
            sys.path.insert(0, root_text)
        old_cwd = os.getcwd()
        try:
            os.chdir(self.root)
            import yaml
            from networks.semantic_codec.LongCatAudioCodec_model import LongCatAudioCodecEncoder

            with config_path.open("r", encoding="utf-8") as handle:
                cfg = yaml.safe_load(handle)["codec_config"]
            self.model = LongCatAudioCodecEncoder(
                encoder_dim=cfg["encoder_dim"],
                encoder_rates=cfg["codec_enc_ratios"],
                latent_dim=cfg["codec_dimension"],
                n_codebooks=cfg["codec_codebooks"],
                codebook_size=cfg["codec_codebook_size"],
                codebook_dim=cfg["codec_codebook_search_dim"],
                input_sample_rate=cfg["input_sample_rate"],
                semantic_tokenizer_type=cfg["semantic_tokenizer_type"],
            )
            state = torch.load(str(ckpt_path), map_location="cpu")
            self.model.load_state_dict(state, strict=False)
        finally:
            os.chdir(old_cwd)
        self.model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def _resample(self, wav: torch.Tensor, source_rate: int) -> torch.Tensor:
        wav = _as_bt(wav).to(self.device)
        if int(source_rate) == self.sample_rate:
            return wav
        if self.device.type == "npu":
            from enhance_dream.npu_spectral import get_npu_resampler

            return get_npu_resampler(source_rate, self.sample_rate, self.device)(wav)
        return torchaudio.functional.resample(wav, int(source_rate), self.sample_rate)

    @torch.no_grad()
    def encode_wav_with_lengths(
        self,
        wav: torch.Tensor,
        *,
        sample_rate: int | None = None,
        valid_lengths: torch.LongTensor | None = None,
    ) -> tuple[torch.LongTensor, torch.LongTensor]:
        source_rate = self.sample_rate if sample_rate is None else int(sample_rate)
        wav = self._resample(wav, source_rate)
        input_width = int(wav.shape[-1])
        lengths = None
        if valid_lengths is not None:
            lengths = valid_lengths.to(self.device, dtype=torch.long)
            if source_rate != self.sample_rate:
                lengths = torch.round(lengths.float() * self.sample_rate / source_rate).long()
            lengths = lengths.clamp(min=1, max=input_width)
        # LongCat's convolutional acoustic path uses a 960-sample hop.  The
        # semantic tokenizer itself reports the exact valid frame counts.
        hop = 960
        padded_width = ((input_width + hop - 1) // hop) * hop
        if padded_width > input_width:
            wav = torch.nn.functional.pad(wav, (0, padded_width - input_width))
        if lengths is None:
            lengths = torch.full((wav.shape[0],), input_width, dtype=torch.long, device=self.device)
        codes, code_lengths = self.model.get_semantic_codes_with_lengths(
            wav.unsqueeze(1), lengths
        )
        codes = codes.long()
        code_lengths = code_lengths.long().clamp(min=1, max=codes.shape[1])
        if codes.numel() and (int(codes.min()) < 0 or int(codes.max()) >= self.codebook_size):
            raise ValueError(
                f"LongCat semantic codes out of range [0, {self.codebook_size}): "
                f"min={int(codes.min())} max={int(codes.max())}"
            )
        return codes, code_lengths

    @torch.no_grad()
    def encode_wav(self, wav: torch.Tensor) -> torch.LongTensor:
        codes, lengths = self.encode_wav_with_lengths(wav)
        if torch.unique(lengths).numel() != 1:
            raise ValueError(f"LongCat semantic batch has unequal code lengths: {lengths.tolist()}")
        return codes[:, : int(lengths[0])]

