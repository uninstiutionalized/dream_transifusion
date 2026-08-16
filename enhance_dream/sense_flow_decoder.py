# enhance_dream/sense_flow_decoder.py
"""Frozen SenSE CFM + BigVGAN waveform decoder for S3 token predictions.

Mirrors the Oracle no-ref path:
``pred_codes + noisy mel → CFM.sample → BigVGAN``, without importing
``sense.infer.utils_infer`` (avoids its top-level side effects).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import torch
import torchaudio

DEFAULT_SENSE_ROOT = Path("/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE")
DEFAULT_FM_CONFIG = DEFAULT_SENSE_ROOT / "ckpts" / "SenSE_Base" / "SenSE_CFM_Base.yaml"
DEFAULT_FM_CKPT = DEFAULT_SENSE_ROOT / "ckpts" / "SenSE_Base" / "SenSE_CFM.safetensors"
DEFAULT_VOCODER_DIR = (
    DEFAULT_SENSE_ROOT / "src" / "sense" / "checkpoints" / "bigvgan_v2_24khz_100band_256x"
)

# Oracle defaults used in SenSE scripts/oracle_token_infer.py
DEFAULT_NFE_STEP = 8
DEFAULT_CFG_STRENGTH = 0.5
DEFAULT_SWAY_SAMPLING_COEF = -1.0
DEFAULT_SEED = 0
DEFAULT_ODE_METHOD = "euler"
S3_SENSE_CODEBOOK_SIZE = 4096

_SENSE_BOOTSTRAPPED = False


def _ensure_sense_src_on_path(sense_root: str | Path) -> Path:
    root = Path(sense_root).resolve()
    src = root / "src"
    if not src.is_dir():
        raise FileNotFoundError(f"SenSE src directory not found: {src}")
    src_str = str(src)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    return root


def _stub_package(name: str, path: Path) -> types.ModuleType:
    """Register a package namespace without executing its ``__init__.py``."""
    existing = sys.modules.get(name)
    if existing is not None and getattr(existing, "__path__", None) is not None:
        return existing
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    mod.__package__ = name
    mod.__file__ = str(path / "__init__.py")
    sys.modules[name] = mod
    return mod


def _load_module_from_file(namespace: str, file_path: Path) -> types.ModuleType:
    if namespace in sys.modules:
        return sys.modules[namespace]
    if not file_path.is_file():
        raise FileNotFoundError(f"SenSE module file not found: {file_path}")
    spec = importlib.util.spec_from_file_location(namespace, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create import spec for {namespace} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[namespace] = mod
    spec.loader.exec_module(mod)
    return mod


def _bootstrap_sense_inference_modules(sense_root: str | Path) -> Path:
    """Load CFM / DiT / MelSpec / BigVGAN without ``sense.model.__init__`` trainers."""
    global _SENSE_BOOTSTRAPPED
    root = _ensure_sense_src_on_path(sense_root)
    if _SENSE_BOOTSTRAPPED:
        return root

    sense_dir = root / "src" / "sense"
    model_dir = sense_dir / "model"
    _stub_package("sense", sense_dir)
    _stub_package("sense.model", model_dir)
    _stub_package("sense.model.backbones", model_dir / "backbones")
    _stub_package("sense.model.vocoder", model_dir / "vocoder")
    _stub_package("sense.model.vocoder.BigVGAN", model_dir / "vocoder" / "BigVGAN")

    # Dependency order for CFM.sample + BigVGAN.
    _load_module_from_file("sense.model.utils", model_dir / "utils.py")
    _load_module_from_file("sense.model.modules", model_dir / "modules.py")
    _load_module_from_file("sense.model.cfm", model_dir / "cfm.py")
    _load_module_from_file("sense.model.backbones.dit", model_dir / "backbones" / "dit.py")
    _load_module_from_file(
        "sense.model.vocoder.BigVGAN.bigvgan",
        model_dir / "vocoder" / "BigVGAN" / "bigvgan.py",
    )

    _SENSE_BOOTSTRAPPED = True
    return root


def _as_mono_batch(wav: torch.Tensor) -> torch.Tensor:
    if wav.ndim == 1:
        return wav.unsqueeze(0)
    if wav.ndim == 2:
        return wav
    if wav.ndim == 3 and wav.shape[1] == 1:
        return wav[:, 0, :]
    raise ValueError(f"Expected waveform [T], [B, T], or [B, 1, T]; got {tuple(wav.shape)}")


def _load_ema_checkpoint(model: torch.nn.Module, ckpt_path: str | Path, device: torch.device) -> None:
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"CFM checkpoint not found: {path}")

    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        # Load to CPU first to avoid peak GPU memory during safetensors read.
        raw = load_file(str(path), device="cpu")
        state = {
            k.replace("ema_model.", ""): v
            for k, v in raw.items()
            if k not in ("initted", "step")
        }
    else:
        checkpoint = torch.load(str(path), map_location=device, weights_only=True)
        if "ema_model_state_dict" in checkpoint:
            state = {
                k.replace("ema_model.", ""): v
                for k, v in checkpoint["ema_model_state_dict"].items()
                if k not in ("initted", "step")
            }
        elif "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        else:
            state = checkpoint

    for key in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
        state.pop(key, None)

    model.load_state_dict(state)


def load_sense_cfm(
    *,
    config_path: str | Path,
    ckpt_path: str | Path,
    device: str | torch.device,
    ode_method: str = DEFAULT_ODE_METHOD,
    sense_root: str | Path = DEFAULT_SENSE_ROOT,
) -> tuple[torch.nn.Module, Any]:
    """Build CFM from yaml + checkpoint. Returns ``(model, mel_spec_cfg)``.

    Bootstraps SenSE CFM modules without executing ``sense.model.__init__``
    (avoids trainer / LLM dependency cascade).
    """
    _bootstrap_sense_inference_modules(sense_root)

    from omegaconf import OmegaConf
    from sense.model.cfm import CFM

    cfg = OmegaConf.load(str(config_path))
    backbone = str(cfg.model.backbone)
    if backbone != "DiT":
        raise ValueError(
            f"SenseFlowDecoder currently supports backbone='DiT' only; got {backbone!r}"
        )
    from sense.model.backbones.dit import DiT

    model_cls = DiT
    mel_spec_cfg = cfg.model.mel_spec
    device = torch.device(device)

    model = CFM(
        transformer=model_cls(
            **cfg.model.arch,
            text_num_embeds=S3_SENSE_CODEBOOK_SIZE,
            mel_dim=mel_spec_cfg.n_mel_channels,
        ),
        mel_spec_kwargs=dict(
            n_fft=mel_spec_cfg.n_fft,
            hop_length=mel_spec_cfg.hop_length,
            win_length=mel_spec_cfg.win_length,
            n_mel_channels=mel_spec_cfg.n_mel_channels,
            target_sample_rate=mel_spec_cfg.target_sample_rate,
            mel_spec_type=mel_spec_cfg.mel_spec_type,
        ),
        odeint_kwargs=dict(method=ode_method),
        vocab_char_map=None,
    ).to(device)

    # BigVGAN CFM path stays float32 (matches SenSE load_fm_model).
    if str(mel_spec_cfg.mel_spec_type) == "bigvgan":
        model = model.to(dtype=torch.float32)

    _load_ema_checkpoint(model, ckpt_path, device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, mel_spec_cfg


def load_bigvgan_vocoder(
    *,
    local_path: str | Path,
    device: str | torch.device,
    sense_root: str | Path = DEFAULT_SENSE_ROOT,
) -> torch.nn.Module:
    _bootstrap_sense_inference_modules(sense_root)
    path = Path(local_path)
    if not path.is_dir():
        raise FileNotFoundError(f"BigVGAN directory not found: {path}")

    from sense.model.vocoder.BigVGAN.bigvgan import BigVGAN

    vocoder = BigVGAN.from_pretrained(str(path), use_cuda_kernel=False)
    vocoder.remove_weight_norm()
    vocoder = vocoder.eval().to(device)
    for param in vocoder.parameters():
        param.requires_grad_(False)
    return vocoder


class SenseFlowDecoder:
    """WaveformDecoder: S3 codes + noisy condition wav → enhanced wav @ 24 kHz."""

    backend_name = "s3_sense"

    def __init__(
        self,
        *,
        sense_root: str | Path = DEFAULT_SENSE_ROOT,
        fm_config_path: str | Path = DEFAULT_FM_CONFIG,
        fm_ckpt_path: str | Path = DEFAULT_FM_CKPT,
        vocoder_path: str | Path = DEFAULT_VOCODER_DIR,
        device: str | torch.device = "cuda",
        sample_rate: int = 24000,
        nfe_step: int = DEFAULT_NFE_STEP,
        cfg_strength: float = DEFAULT_CFG_STRENGTH,
        sway_sampling_coef: float = DEFAULT_SWAY_SAMPLING_COEF,
        seed: int | None = DEFAULT_SEED,
        ode_method: str = DEFAULT_ODE_METHOD,
        match_rms: bool = True,
        fm_model: torch.nn.Module | None = None,
        vocoder: torch.nn.Module | None = None,
        mel_spec: torch.nn.Module | None = None,
        mel_spec_cfg: Any | None = None,
    ):
        self.device = torch.device(device)
        self.sample_rate = int(sample_rate)
        self.nfe_step = int(nfe_step)
        self.cfg_strength = float(cfg_strength)
        self.sway_sampling_coef = float(sway_sampling_coef)
        self.seed = seed
        self.match_rms = bool(match_rms)
        self._resamplers: dict[tuple[int, int], torchaudio.transforms.Resample] = {}

        if fm_model is None or vocoder is None or mel_spec is None:
            sense_root = _bootstrap_sense_inference_modules(sense_root)
            if fm_model is None or mel_spec_cfg is None:
                fm_model, mel_spec_cfg = load_sense_cfm(
                    config_path=fm_config_path,
                    ckpt_path=fm_ckpt_path,
                    device=self.device,
                    ode_method=ode_method,
                    sense_root=sense_root,
                )
            if vocoder is None:
                vocoder = load_bigvgan_vocoder(
                    local_path=vocoder_path,
                    device=self.device,
                    sense_root=sense_root,
                )
            if mel_spec is None:
                from sense.model.modules import MelSpec

                mel_spec = MelSpec(
                    n_fft=mel_spec_cfg.n_fft,
                    hop_length=mel_spec_cfg.hop_length,
                    win_length=mel_spec_cfg.win_length,
                    n_mel_channels=mel_spec_cfg.n_mel_channels,
                    target_sample_rate=mel_spec_cfg.target_sample_rate,
                    mel_spec_type=mel_spec_cfg.mel_spec_type,
                ).to(self.device)

        if mel_spec_cfg is None:
            raise ValueError("mel_spec_cfg is required when injecting custom modules")

        self.fm_model = fm_model.to(self.device)
        self.vocoder = vocoder.to(self.device)
        self.mel_spec = mel_spec.to(self.device)
        self.mel_spec_cfg = mel_spec_cfg
        self.mel_spec_type = str(mel_spec_cfg.mel_spec_type)
        self.cfm_sample_rate = int(mel_spec_cfg.target_sample_rate)
        self.hop_length = int(mel_spec_cfg.hop_length)
        if self.sample_rate != self.cfm_sample_rate:
            raise ValueError(
                f"SenseFlowDecoder sample_rate={self.sample_rate} must match CFM "
                f"target_sample_rate={self.cfm_sample_rate}"
            )

        self.fm_model.eval()
        self.vocoder.eval()
        self.mel_spec.eval()

    def _get_resampler(self, source_rate: int) -> torchaudio.transforms.Resample | None:
        if source_rate == self.cfm_sample_rate:
            return None
        key = (source_rate, self.cfm_sample_rate)
        resampler = self._resamplers.get(key)
        if resampler is None:
            resampler = torchaudio.transforms.Resample(source_rate, self.cfm_sample_rate).to(
                self.device
            )
            self._resamplers[key] = resampler
        return resampler

    def _prepare_condition(
        self,
        condition_wav: torch.Tensor,
        condition_sample_rate: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(noisy_mel [B, N, D], target_rms [B])``."""
        wav = _as_mono_batch(condition_wav).to(self.device, dtype=torch.float32)
        src_sr = int(condition_sample_rate or self.sample_rate)
        resampler = self._get_resampler(src_sr)
        if resampler is not None:
            wav = resampler(wav)

        target_rms = torch.sqrt(torch.mean(torch.square(wav), dim=-1).clamp_min(1e-12))
        # MelSpec expects [B, T] → [B, n_mel, frames]; CFM wants [B, frames, n_mel].
        noisy_mel = self.mel_spec(wav).permute(0, 2, 1).to(self.device)
        return noisy_mel, target_rms

    def _vocode(self, generated_mel: torch.Tensor) -> torch.Tensor:
        # generated: [B, frames, n_mel] → BigVGAN wants [B, n_mel, frames]
        mel = generated_mel.permute(0, 2, 1).to(torch.float32)
        if self.mel_spec_type == "vocos":
            wave = self.vocoder.decode(mel)
        else:
            wave = self.vocoder(mel)
        if wave.ndim == 3:
            wave = wave.squeeze(1)
        return wave

    @torch.inference_mode()
    def decode_to_wav(
        self,
        codes: torch.LongTensor,
        *,
        condition_wav: torch.Tensor | None = None,
        condition_sample_rate: int | None = None,
        valid_lengths: torch.Tensor | None = None,
        code_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if condition_wav is None:
            raise ValueError(
                "SenseFlowDecoder requires condition_wav (noisy audio); "
                "SenSE CFM is conditional and cannot decode codes alone."
            )
        if codes.ndim == 1:
            codes = codes.unsqueeze(0)
        if codes.ndim != 2:
            raise ValueError(f"Expected codes [B, L] or [L]; got {tuple(codes.shape)}")

        noisy_mel, target_rms = self._prepare_condition(condition_wav, condition_sample_rate)
        batch = codes.shape[0]
        if noisy_mel.shape[0] != batch:
            raise ValueError(
                f"Batch mismatch: codes B={batch} vs condition_wav B={noisy_mel.shape[0]}"
            )

        wav_for_mel = _as_mono_batch(condition_wav)
        if valid_lengths is None:
            mel_lens = torch.full(
                (batch,),
                noisy_mel.shape[1],
                device=self.device,
                dtype=torch.long,
            )
        else:
            src_sr = int(condition_sample_rate or self.sample_rate)
            cond_sr_samples = wav_for_mel.shape[-1]
            if int(src_sr) != int(self.sample_rate):
                # _prepare_condition already resampled; scale lengths onto the
                # waveform actually fed to MelSpec (match noisy_mel frames).
                ratio = float(noisy_mel.shape[1]) / float(max(cond_sr_samples, 1))
            else:
                ratio = float(noisy_mel.shape[1]) / float(max(cond_sr_samples, 1))
            scaled = valid_lengths.to(device=self.device, dtype=torch.float32) * ratio
            mel_lens = torch.clamp(scaled.round().long(), min=1, max=noisy_mel.shape[1])
        ref_lens = torch.zeros(batch, device=self.device, dtype=torch.long)
        tokens = codes.to(self.device, dtype=torch.long)
        if code_lengths is not None:
            pad = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0) >= code_lengths.to(
                device=tokens.device
            ).unsqueeze(1)
            tokens = tokens.masked_fill(pad, 0)

        generated, _ = self.fm_model.sample(
            cond=noisy_mel,
            cond_noisy=noisy_mel,
            text=tokens,
            duration=mel_lens,
            lens=ref_lens,
            steps=self.nfe_step,
            cfg_strength=self.cfg_strength,
            sway_sampling_coef=self.sway_sampling_coef,
            no_ref_audio=True,
            no_noisy_audio=False,
            no_token=False,
            seed=self.seed,
        )

        wave = self._vocode(generated)
        if self.match_rms:
            gen_rms = torch.sqrt(torch.mean(torch.square(wave), dim=-1).clamp_min(1e-12))
            wave = wave / gen_rms.unsqueeze(-1) * target_rms.unsqueeze(-1)
        return wave.cpu() if wave.device.type != "cpu" else wave
