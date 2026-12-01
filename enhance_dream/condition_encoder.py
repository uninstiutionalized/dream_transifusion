from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio.functional as AF
import torchaudio.transforms as AT
from torch import nn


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


def condition_length_from_audio(audio: torch.Tensor, sample_rate: int, rate_hz: float) -> int:
    if rate_hz <= 0:
        raise ValueError(f"condition_rate_hz must be positive, got {rate_hz}")
    return max(1, int(round(audio.shape[-1] * float(rate_hz) / float(sample_rate))))


class SinusoidalPositionEncoding(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"Expected [B, T, C], got {tuple(x.shape)}")
        length = x.shape[1]
        channels = x.shape[2]
        position = torch.arange(length, device=x.device, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, channels, 2, device=x.device, dtype=torch.float32)
            * (-math.log(10000.0) / channels)
        )
        pe = torch.zeros(length, channels, device=x.device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        return x + pe.to(dtype=x.dtype).unsqueeze(0)


class MelAcousticEncoder(nn.Module):
    """Continuous log-Mel acoustic condition encoder."""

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
        self._npu_frontends = {}

    def _get_npu_frontend(self, device: torch.device):
        key = str(device)
        frontend = self._npu_frontends.get(key)
        if frontend is None:
            from enhance_dream.npu_spectral import NPUAudioFrontend

            frontend = NPUAudioFrontend(device)
            self._npu_frontends[key] = frontend
        return frontend

    def forward(self, audio: torch.Tensor, sample_rate: int, target_len: int | None = None) -> torch.Tensor:
        audio = _to_mono(audio).to(dtype=torch.float32)
        frontend = self._get_npu_frontend(audio.device) if audio.device.type == "npu" else None
        if sample_rate != self.sample_rate:
            audio = (
                frontend.resample(audio, sample_rate, self.sample_rate)
                if frontend is not None
                else AF.resample(audio, sample_rate, self.sample_rate)
            )

        # CANN's real STFT path is numerically equivalent to torchaudio's
        # power spectrogram and keeps the full waveform on the accelerator.
        if audio.device.type == "npu":
            assert frontend is not None
            mel = frontend.mel_spectrogram(
                audio,
                sample_rate=self.sample_rate,
                n_fft=self.mel.n_fft,
                hop_length=self.mel.hop_length,
                win_length=self.mel.win_length,
                n_mels=self.mel.n_mels,
                f_min=self.mel.mel_scale.f_min,
                f_max=self.mel.mel_scale.f_max,
                power=2.0,
                center=True,
            )
        else:
            mel = self.mel(audio)
        mel = mel.clamp_min(self.log_eps).log()
        mel = mel.transpose(1, 2)
        if target_len is not None:
            mel = align_time(mel, target_len)
        return torch.nan_to_num(self.projector(mel), nan=0.0, posinf=1.0, neginf=-1.0)


def _is_microsoft_wavlm_pt(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() == ".pt"


def _load_microsoft_wavlm_pt(checkpoint_path: str):
    """Load Microsoft unilm / fairseq-style WavLM ``.pt`` checkpoint."""
    from third_party.wavlm_ms.WavLM import WavLM, WavLMConfig

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "cfg" not in checkpoint or "model" not in checkpoint:
        raise ValueError(
            f"Expected Microsoft WavLM checkpoint with keys 'cfg' and 'model', got {type(checkpoint)} "
            f"keys={list(checkpoint.keys()) if isinstance(checkpoint, dict) else 'n/a'}"
        )
    cfg = WavLMConfig(checkpoint["cfg"])
    model = WavLM(cfg)
    model.load_state_dict(checkpoint["model"])
    return model, cfg


def _load_huggingface_wavlm(wavlm_path: str):
    from transformers import WavLMModel

    return WavLMModel.from_pretrained(wavlm_path)


def _load_openai_whisper_encoder(whisper_path: str):
    """Load a local OpenAI Whisper checkpoint without triggering a download."""
    path = Path(whisper_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Whisper checkpoint does not exist: {path}. "
            "Provide a local OpenAI Whisper large-v3.pt via --whisper-path."
        )
    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError(
            "Whisper semantic encoding requires the 'openai-whisper' package."
        ) from exc
    model = whisper.load_model(name=str(path), device="cpu")
    return model.encoder, whisper.log_mel_spectrogram


class ScalarLayerMix(nn.Module):
    """Learn a normalized scalar mixture over frozen encoder layers."""

    def __init__(self, num_layers: int, init: str = "uniform") -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if init not in {"uniform", "last"}:
            raise ValueError(f"Unknown layer-mix initialization: {init}")
        self.logits = nn.Parameter(torch.zeros(num_layers, dtype=torch.float32))
        if init == "last":
            with torch.no_grad():
                self.logits.fill_(-5.0)
                self.logits[-1] = 5.0

    def normalized_weights(self) -> torch.Tensor:
        return self.logits.softmax(dim=0)

    def forward(self, hidden_states: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        if len(hidden_states) != self.logits.numel():
            raise ValueError(
                f"Expected {self.logits.numel()} hidden states, got {len(hidden_states)}"
            )
        reference = hidden_states[0]
        if any(state.shape != reference.shape for state in hidden_states):
            raise ValueError("Semantic encoder hidden-state shapes do not match")
        weights = self.normalized_weights()
        mixed = torch.zeros_like(reference)
        for weight, state in zip(weights, hidden_states):
            mixed = mixed + weight.to(device=state.device, dtype=state.dtype) * state
        return mixed


class WavLMSemanticEncoder(nn.Module):
    """Frozen WavLM semantic condition encoder.

    ``wavlm_path`` may be:
    - a Microsoft WavLM ``.pt`` file (``cfg`` + ``model``), or
    - a HuggingFace model id / local transformers directory.
    """

    def __init__(
        self,
        hidden_size: int,
        wavlm_path: str = "microsoft/wavlm-base-plus",
        wavlm_sample_rate: int = 16000,
        d_model: int | None = None,
        dropout: float = 0.0,
        layer_weighting: bool = False,
        layer_weighting_init: str = "uniform",
    ) -> None:
        super().__init__()
        self.wavlm_sample_rate = wavlm_sample_rate
        path = Path(wavlm_path)
        if _is_microsoft_wavlm_pt(path):
            self.wavlm, self._ms_cfg = _load_microsoft_wavlm_pt(str(path))
            self._backend = "microsoft_pt"
            wavlm_hidden_size = int(self._ms_cfg.encoder_embed_dim)
            num_hidden_layers = int(self._ms_cfg.encoder_layers)
        else:
            self.wavlm = _load_huggingface_wavlm(wavlm_path)
            self._ms_cfg = None
            self._backend = "huggingface"
            wavlm_hidden_size = int(self.wavlm.config.hidden_size)
            num_hidden_layers = int(self.wavlm.config.num_hidden_layers)

        for param in self.wavlm.parameters():
            param.requires_grad_(False)
        self.wavlm.eval()
        self.layer_mix = (
            ScalarLayerMix(num_hidden_layers, init=layer_weighting_init)
            if layer_weighting
            else None
        )

        d_model = d_model or hidden_size
        self.projector = nn.Sequential(
            nn.LayerNorm(wavlm_hidden_size),
            nn.Linear(wavlm_hidden_size, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, hidden_size),
        )
        # Keep the fixed NPU DSP kernels alive across training steps. Creating
        # NPUResampler on every WavLM call rebuilds the torchaudio sinc kernel
        # on CPU and copies it back to the accelerator, which is a hidden
        # per-step CPU cost on the Dream+DiT path. WavLM uses the shared
        # process-local resampler cache instead of constructing all Mel filter
        # banks or a new sinc kernel on every call.
    def freeze_backbone(self) -> None:
        for param in self.wavlm.parameters():
            param.requires_grad_(False)
        self.wavlm.eval()

    def _extract_features(self, audio: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        if self._backend == "microsoft_pt":
            if self._ms_cfg is not None and self._ms_cfg.normalize:
                # Official WavLM expects per-utterance layer-norm over the waveform.
                audio = F.layer_norm(audio, audio.shape[-1:])
            layer = int(self._ms_cfg.encoder_layers) if self._ms_cfg is not None else None
            if self.layer_mix is None:
                return self.wavlm.extract_features(audio, mask=False, output_layer=layer)[0]
            feature_and_layers, _ = self.wavlm.extract_features(
                audio,
                mask=False,
                output_layer=layer,
                ret_layer_results=True,
            )
            final_features, layer_results = feature_and_layers
            # result[0] is [T, B, C]. The first item is the pre-transformer
            # state; mix only the actual transformer layer outputs.
            hidden_states = [result[0].transpose(0, 1) for result in layer_results[1:]]
            if not hidden_states:
                raise RuntimeError("Microsoft WavLM returned no transformer layer states")
            hidden_states[-1] = final_features
            return hidden_states
        wavlm_out = self.wavlm(
            input_values=audio,
            output_hidden_states=self.layer_mix is not None,
            return_dict=True,
        )
        if self.layer_mix is None:
            return wavlm_out.last_hidden_state
        if wavlm_out.hidden_states is None or len(wavlm_out.hidden_states) <= 1:
            raise RuntimeError("Hugging Face WavLM returned no transformer layer states")
        hidden_states = list(wavlm_out.hidden_states[1:])
        hidden_states[-1] = wavlm_out.last_hidden_state
        return hidden_states

    def forward(self, audio: torch.Tensor, sample_rate: int, target_len: int | None = None) -> torch.Tensor:
        audio = _to_mono(audio).to(dtype=torch.float32)
        if sample_rate != self.wavlm_sample_rate:
            if audio.device.type == "npu":
                # torchaudio's functional resampler is not the production
                # device path on Ascend.  Use the same real NPU sinc kernel
                # as Whisper/S3/Mel so the Dream condition branch never
                # silently crosses back to CPU.
                from enhance_dream.npu_spectral import get_npu_resampler

                audio = get_npu_resampler(
                    sample_rate, self.wavlm_sample_rate, audio.device
                )(audio)
            else:
                audio = AF.resample(audio, sample_rate, self.wavlm_sample_rate)

        wavlm_device = next(self.wavlm.parameters()).device
        wavlm_dtype = next(self.wavlm.parameters()).dtype
        audio = audio.to(device=wavlm_device, dtype=wavlm_dtype)

        self.wavlm.eval()
        with torch.no_grad():
            features = self._extract_features(audio)

        if self.layer_mix is not None:
            if not isinstance(features, list):
                raise RuntimeError("Layer weighting expected a list of WavLM hidden states")
            # WavLM remains frozen, but this operation must stay outside
            # no_grad so the scalar layer weights receive gradients.
            features = self.layer_mix(features)

        features = features.to(device=self.projector[0].weight.device, dtype=torch.float32)
        if target_len is not None:
            features = align_time(features, target_len)
        return torch.nan_to_num(self.projector(features), nan=0.0, posinf=1.0, neginf=-1.0)


class WhisperSemanticEncoder(nn.Module):
    """Frozen OpenAI Whisper encoder with variable-length audio support.

    Only a local OpenAI Whisper ``.pt`` checkpoint is accepted so model
    construction never downloads weights implicitly.
    """

    def __init__(
        self,
        hidden_size: int,
        whisper_path: str,
        whisper_sample_rate: int = 16000,
        d_model: int | None = None,
        dropout: float = 0.0,
        layer_weighting: bool = False,
        layer_weighting_init: str = "uniform",
    ) -> None:
        super().__init__()
        self.whisper_sample_rate = whisper_sample_rate
        self.whisper, self._log_mel_spectrogram = _load_openai_whisper_encoder(whisper_path)
        whisper_hidden_size = int(self.whisper.conv1.out_channels)
        self.n_mels = int(self.whisper.conv1.in_channels)
        num_hidden_layers = len(self.whisper.blocks)
        self.freeze_backbone()
        self.layer_mix = (
            ScalarLayerMix(num_hidden_layers, init=layer_weighting_init)
            if layer_weighting
            else None
        )

        d_model = d_model or hidden_size
        self.projector = nn.Sequential(
            nn.LayerNorm(whisper_hidden_size),
            nn.Linear(whisper_hidden_size, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, hidden_size),
        )
        self._npu_frontends = {}

    def _get_npu_frontend(self, device: torch.device):
        key = str(device)
        frontend = self._npu_frontends.get(key)
        if frontend is None:
            from enhance_dream.npu_spectral import NPUAudioFrontend

            frontend = NPUAudioFrontend(device)
            self._npu_frontends[key] = frontend
        return frontend

    def freeze_backbone(self) -> None:
        for param in self.whisper.parameters():
            param.requires_grad_(False)
        self.whisper.eval()

    def _extract_features(self, mel: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        x = F.gelu(self.whisper.conv1(mel))
        x = F.gelu(self.whisper.conv2(x))
        x = x.permute(0, 2, 1)
        max_positions = int(self.whisper.positional_embedding.shape[0])
        if x.shape[1] > max_positions:
            raise ValueError(
                f"Whisper input produces {x.shape[1]} frames, exceeding its "
                f"{max_positions}-frame positional context"
            )
        x = (x + self.whisper.positional_embedding[: x.shape[1]]).to(x.dtype)
        if self.layer_mix is None:
            for block in self.whisper.blocks:
                x = block(x)
            return self.whisper.ln_post(x)

        hidden_states = []
        for block in self.whisper.blocks:
            x = block(x)
            hidden_states.append(x)
        if not hidden_states:
            raise RuntimeError("Whisper returned no transformer layer states")
        return hidden_states

    def forward(self, audio: torch.Tensor, sample_rate: int, target_len: int | None = None) -> torch.Tensor:
        audio = _to_mono(audio).to(dtype=torch.float32)
        frontend = self._get_npu_frontend(audio.device) if audio.device.type == "npu" else None
        if sample_rate != self.whisper_sample_rate:
            audio = (
                frontend.resample(audio, sample_rate, self.whisper_sample_rate)
                if frontend is not None
                else AF.resample(audio, sample_rate, self.whisper_sample_rate)
            )

        whisper_param = next(self.whisper.parameters())
        audio = audio.to(device=whisper_param.device, dtype=torch.float32)
        if audio.device.type == "npu" and frontend is None:
            frontend = self._get_npu_frontend(audio.device)
        self.whisper.eval()
        with torch.no_grad():
            if audio.device.type == "npu":
                # OpenAI Whisper's log-Mel is real STFT + per-utterance
                # dB-clamping.  The shared implementation uses the same
                # 400/160 parameters and filter bank without a host copy.
                assert frontend is not None
                mel = frontend.whisper_log_mel(audio, n_mels=self.n_mels)
            else:
                mel = self._log_mel_spectrogram(audio, n_mels=self.n_mels)
            mel = mel.to(device=whisper_param.device, dtype=whisper_param.dtype)
            features = self._extract_features(mel)

        if self.layer_mix is not None:
            if not isinstance(features, list):
                raise RuntimeError("Layer weighting expected a list of Whisper hidden states")
            # Keep the frozen Whisper stack out of autograd while allowing
            # gradients through the scalar mixture.
            features = self.whisper.ln_post(self.layer_mix(features))

        features = features.to(device=self.projector[0].weight.device, dtype=torch.float32)
        if target_len is not None:
            features = align_time(features, target_len)
        return torch.nan_to_num(self.projector(features), nan=0.0, posinf=1.0, neginf=-1.0)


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
        condition_time_mode: str = "target",
        condition_rate_hz: float = 50.0,
        sample_rate: int = 24000,
        mel_n_fft: int = 1024,
        mel_hop_length: int = 320,
        mel_n_mels: int = 128,
        wavlm_path: str = "microsoft/wavlm-base-plus",
        wavlm_sample_rate: int = 16000,
        whisper_path: str | None = None,
        whisper_sample_rate: int = 16000,
        fusion_hidden_size: int = 1024,
        fusion_num_layers: int = 2,
        fusion_num_heads: int = 8,
        fusion_ffn_size: int = 4096,
        dropout: float = 0.0,
        wavlm_layer_weighting: bool = False,
        wavlm_layer_weighting_init: str = "uniform",
        whisper_layer_weighting: bool = False,
        whisper_layer_weighting_init: str = "uniform",
    ) -> None:
        super().__init__()
        condition_mode = {
            "semantic": "wavlm",
            "mel_semantic": "mel_wavlm",
        }.get(condition_mode, condition_mode)
        condition_time_mode = {
            "semantic_native": "wavlm_native",
        }.get(condition_time_mode, condition_time_mode)
        if condition_mode not in {"mel", "wavlm", "mel_wavlm"}:
            raise ValueError(f"Unknown condition_mode: {condition_mode}")
        if semantic_backbone not in {"wavlm", "whisper", "spear", "none"}:
            raise ValueError(f"Unknown semantic_backbone: {semantic_backbone}")
        if fusion_mode not in {"gated_mlp", "concat_mlp", "sum", "transformer"}:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")
        if condition_time_mode not in {"target", "fixed_rate", "wavlm_native"}:
            raise ValueError(f"Unknown condition_time_mode: {condition_time_mode}")

        self.hidden_size = hidden_size
        self.condition_mode = condition_mode
        self.semantic_backbone = semantic_backbone
        self.fusion_mode = fusion_mode
        self.condition_time_mode = condition_time_mode
        self.condition_rate_hz = condition_rate_hz
        self.stream_hidden_size = fusion_hidden_size if fusion_mode == "transformer" else hidden_size

        self.acoustic_encoder = None
        if "mel" in condition_mode:
            self.acoustic_encoder = MelAcousticEncoder(
                hidden_size=self.stream_hidden_size,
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
                    hidden_size=self.stream_hidden_size,
                    wavlm_path=wavlm_path,
                    wavlm_sample_rate=wavlm_sample_rate,
                    dropout=dropout,
                    layer_weighting=wavlm_layer_weighting,
                    layer_weighting_init=wavlm_layer_weighting_init,
                )
            elif semantic_backbone == "whisper":
                if not whisper_path:
                    raise ValueError(
                        "semantic_backbone='whisper' requires a local --whisper-path"
                    )
                self.semantic_encoder = WhisperSemanticEncoder(
                    hidden_size=self.stream_hidden_size,
                    whisper_path=whisper_path,
                    whisper_sample_rate=whisper_sample_rate,
                    dropout=dropout,
                    layer_weighting=whisper_layer_weighting,
                    layer_weighting_init=whisper_layer_weighting_init,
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
            elif fusion_mode == "transformer":
                self.fuse_in = nn.Sequential(
                    nn.LayerNorm(self.stream_hidden_size * 2),
                    nn.Linear(self.stream_hidden_size * 2, fusion_hidden_size),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=fusion_hidden_size,
                    nhead=fusion_num_heads,
                    dim_feedforward=fusion_ffn_size,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.position_encoding = SinusoidalPositionEncoding()
                self.fuse = nn.TransformerEncoder(
                    encoder_layer,
                    num_layers=fusion_num_layers,
                    norm=nn.LayerNorm(fusion_hidden_size),
                )
                self.fuse_out = nn.Linear(fusion_hidden_size, hidden_size)
            else:
                self.fuse = None
        else:
            self.fuse = None

        self.single_out = None
        if condition_mode != "mel_wavlm" and self.stream_hidden_size != hidden_size:
            self.single_out = nn.Linear(self.stream_hidden_size, hidden_size)
        self.output_norm = nn.LayerNorm(hidden_size)

    def freeze_feature_extractors(self) -> None:
        if self.semantic_encoder is None:
            return
        freeze_backbone = getattr(self.semantic_encoder, "freeze_backbone", None)
        if freeze_backbone is not None:
            freeze_backbone()

    def train(self, mode: bool = True):
        """Keep frozen semantic backbones in eval mode during Dream training.

        ``nn.Module.train()`` recurses into every child and would otherwise
        undo ``freeze_feature_extractors()`` whenever the top-level Dream
        model enters training mode.  The learned projector/fusion layers
        still follow the requested mode; only the frozen WavLM/Whisper stack
        is pinned to eval so dropout and layerdrop cannot change conditions.
        """
        super().train(mode)
        self.freeze_feature_extractors()
        return self

    def _condition_len(self, audio: torch.Tensor, sample_rate: int, target_len: int) -> int | None:
        if self.condition_time_mode == "target":
            return target_len
        if self.condition_time_mode == "fixed_rate":
            return condition_length_from_audio(_to_mono(audio), sample_rate, self.condition_rate_hz)
        return None

    def forward(self, audio: torch.Tensor, sample_rate: int, target_len: int) -> torch.Tensor:
        acoustic = None
        semantic = None
        condition_len = self._condition_len(audio, sample_rate, target_len)

        if self.acoustic_encoder is not None:
            acoustic = self.acoustic_encoder(audio, sample_rate=sample_rate, target_len=condition_len)
        if self.semantic_encoder is not None:
            semantic = self.semantic_encoder(audio, sample_rate=sample_rate, target_len=condition_len)

        if self.condition_time_mode == "wavlm_native":
            if semantic is not None:
                native_len = semantic.shape[1]
            elif acoustic is not None:
                native_len = acoustic.shape[1]
            else:
                native_len = target_len
            if acoustic is not None and acoustic.shape[1] != native_len:
                acoustic = align_time(acoustic, native_len)
            if semantic is not None and semantic.shape[1] != native_len:
                semantic = align_time(semantic, native_len)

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
            elif self.fusion_mode == "transformer":
                fused = self.fuse_in(combined)
                fused = self.position_encoding(fused)
                out = self.fuse_out(self.fuse(fused))
            else:
                out = acoustic + semantic

        if out is None:
            raise RuntimeError("Condition encoder produced no output")
        if self.single_out is not None:
            out = self.single_out(out)
        out = self.output_norm(out)
        return torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
