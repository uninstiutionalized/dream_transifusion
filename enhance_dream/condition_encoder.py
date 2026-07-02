from __future__ import annotations

import torch
import torch.nn.functional as F
import torchaudio.functional as AF
import torchaudio.transforms as AT
from torch import nn
from transformers import WavLMModel


def _to_mono(audio: torch.Tensor) -> torch.Tensor:
    if audio.dim() == 3:
        return audio.mean(dim=1)
    if audio.dim() == 2:
        return audio
    raise ValueError(f"Expected audio shaped [B, T] or [B, C, T], got {tuple(audio.shape)}")


def align_time(features: torch.Tensor, target_len: int) -> torch.Tensor:
    """Resize [B, T, C] features to [B, target_len, C]."""
    if features.dim() != 3:
        raise ValueError(f"Expected features shaped [B, T, C], got {tuple(features.shape)}")
    if features.shape[1] == target_len:
        return features
    return F.interpolate(
        features.transpose(1, 2),
        size=target_len,
        mode="linear",
        align_corners=False,
    ).transpose(1, 2)


class MelAcousticEncoder(nn.Module):
    """Continuous 75 Hz log-Mel acoustic condition encoder."""

    def __init__(
        self,
        hidden_size: int,
        sample_rate: int = 24000,
        n_fft: int = 1024,
        hop_length: int = 320,
        n_mels: int = 128,
        f_min: float = 0.0,
        f_max: float | None = None,
        log_eps: float = 1e-5,
        d_model: int = 1024,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.log_eps = log_eps
        self.mel = AT.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max if f_max is not None else sample_rate / 2,
            center=True,
            power=2.0,
        )
        self.projector = nn.Sequential(
            nn.LayerNorm(n_mels),
            nn.Linear(n_mels, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, hidden_size),
        )

    def forward(self, audio: torch.Tensor, sample_rate: int, target_len: int) -> torch.Tensor:
        audio = _to_mono(audio).to(dtype=torch.float32)
        if sample_rate != self.sample_rate:
            audio = AF.resample(audio, sample_rate, self.sample_rate)

        mel = self.mel(audio).clamp_min(self.log_eps).log()
        mel = mel.transpose(1, 2)
        mel = align_time(mel, target_len)
        return self.projector(mel)


class WavLMSemanticEncoder(nn.Module):
    """Frozen WavLM semantic condition encoder."""

    def __init__(
        self,
        hidden_size: int,
        wavlm_path: str = "microsoft/wavlm-base-plus",
        wavlm_sample_rate: int = 16000,
        d_model: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained(wavlm_path)
        self.wavlm_sample_rate = wavlm_sample_rate
        for param in self.wavlm.parameters():
            param.requires_grad_(False)
        self.wavlm.eval()

        wavlm_hidden_size = self.wavlm.config.hidden_size
        d_model = d_model or hidden_size
        self.projector = nn.Sequential(
            nn.LayerNorm(wavlm_hidden_size),
            nn.Linear(wavlm_hidden_size, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, hidden_size),
        )

    def forward(self, audio: torch.Tensor, sample_rate: int, target_len: int) -> torch.Tensor:
        audio = _to_mono(audio).to(dtype=torch.float32)
        if sample_rate != self.wavlm_sample_rate:
            audio = AF.resample(audio, sample_rate, self.wavlm_sample_rate)

        wavlm_device = next(self.wavlm.parameters()).device
        wavlm_dtype = next(self.wavlm.parameters()).dtype
        audio = audio.to(device=wavlm_device, dtype=wavlm_dtype)

        self.wavlm.eval()
        with torch.no_grad():
            wavlm_out = self.wavlm(input_values=audio, return_dict=True)
            features = wavlm_out.last_hidden_state

        features = features.to(device=self.projector[0].weight.device, dtype=torch.float32)
        features = align_time(features, target_len)
        return self.projector(features)


class SPEARSemanticEncoder(nn.Module):
    """Placeholder for a future SPEAR semantic encoder with the same output contract."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        raise NotImplementedError(
            "SPEARSemanticEncoder is an interface placeholder. "
            "Wire a SPEAR checkpoint/API here and return [B, target_len, hidden_size]."
        )


class FusionConditionEncoder(nn.Module):
    """Fuse acoustic and semantic condition streams into Dream embedding space."""

    def __init__(
        self,
        hidden_size: int,
        condition_mode: str = "mel_wavlm",
        semantic_backbone: str = "wavlm",
        fusion_mode: str = "gated_mlp",
        sample_rate: int = 24000,
        mel_n_fft: int = 1024,
        mel_hop_length: int = 320,
        mel_n_mels: int = 128,
        wavlm_path: str = "microsoft/wavlm-base-plus",
        wavlm_sample_rate: int = 16000,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if condition_mode not in {"mel", "wavlm", "mel_wavlm"}:
            raise ValueError(f"Unknown condition_mode: {condition_mode}")
        if semantic_backbone not in {"wavlm", "spear", "none"}:
            raise ValueError(f"Unknown semantic_backbone: {semantic_backbone}")
        if fusion_mode not in {"gated_mlp", "concat_mlp", "sum"}:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

        self.hidden_size = hidden_size
        self.condition_mode = condition_mode
        self.semantic_backbone = semantic_backbone
        self.fusion_mode = fusion_mode

        self.acoustic_encoder = None
        if "mel" in condition_mode:
            self.acoustic_encoder = MelAcousticEncoder(
                hidden_size=hidden_size,
                sample_rate=sample_rate,
                n_fft=mel_n_fft,
                hop_length=mel_hop_length,
                n_mels=mel_n_mels,
                dropout=dropout,
            )

        self.semantic_encoder = None
        if condition_mode in {"wavlm", "mel_wavlm"}:
            if semantic_backbone == "wavlm":
                self.semantic_encoder = WavLMSemanticEncoder(
                    hidden_size=hidden_size,
                    wavlm_path=wavlm_path,
                    wavlm_sample_rate=wavlm_sample_rate,
                    dropout=dropout,
                )
            elif semantic_backbone == "spear":
                self.semantic_encoder = SPEARSemanticEncoder()
            else:
                raise ValueError("condition_mode requires a semantic_backbone, got 'none'")

        if condition_mode == "mel_wavlm":
            if fusion_mode == "gated_mlp":
                self.gate = nn.Sequential(
                    nn.LayerNorm(hidden_size * 2),
                    nn.Linear(hidden_size * 2, hidden_size),
                    nn.Sigmoid(),
                )
                self.fuse = nn.Sequential(
                    nn.LayerNorm(hidden_size * 2),
                    nn.Linear(hidden_size * 2, hidden_size),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_size, hidden_size),
                )
            elif fusion_mode == "concat_mlp":
                self.fuse = nn.Sequential(
                    nn.LayerNorm(hidden_size * 2),
                    nn.Linear(hidden_size * 2, hidden_size),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_size, hidden_size),
                )
            else:
                self.fuse = None
        else:
            self.fuse = None

        self.output_norm = nn.LayerNorm(hidden_size)

    def freeze_feature_extractors(self) -> None:
        if self.semantic_encoder is None:
            return
        wavlm = getattr(self.semantic_encoder, "wavlm", None)
        if wavlm is not None:
            for param in wavlm.parameters():
                param.requires_grad_(False)
            wavlm.eval()

    def forward(self, audio: torch.Tensor, sample_rate: int, target_len: int) -> torch.Tensor:
        acoustic = None
        semantic = None

        if self.acoustic_encoder is not None:
            acoustic = self.acoustic_encoder(audio, sample_rate=sample_rate, target_len=target_len)
        if self.semantic_encoder is not None:
            semantic = self.semantic_encoder(audio, sample_rate=sample_rate, target_len=target_len)

        if self.condition_mode == "mel":
            out = acoustic
        elif self.condition_mode == "wavlm":
            out = semantic
        else:
            if acoustic is None or semantic is None:
                raise RuntimeError("mel_wavlm fusion requires both acoustic and semantic encoders")
            combined = torch.cat([acoustic, semantic], dim=-1)
            if self.fusion_mode == "gated_mlp":
                gate = self.gate(combined)
                fused = self.fuse(combined)
                out = fused + gate * acoustic + (1.0 - gate) * semantic
            elif self.fusion_mode == "concat_mlp":
                out = self.fuse(combined)
            else:
                out = acoustic + semantic

        if out is None:
            raise RuntimeError("Condition encoder produced no output")
        return self.output_norm(out)
