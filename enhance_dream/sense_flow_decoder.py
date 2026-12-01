# enhance_dream/sense_flow_decoder.py
"""Frozen SenSE CFM + BigVGAN waveform decoder for S3 token predictions.

Mirrors the Oracle no-ref path:
``pred_codes + noisy mel → CFM.sample → BigVGAN``, without importing
``sense.infer.utils_infer`` (avoids its top-level side effects).
"""

from __future__ import annotations

import importlib.util
import _pickle
import sys
import types
from pathlib import Path
from typing import Any

import torch

from enhance_dream.device import resolve_device
import torchaudio

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SENSE_SRC = _REPO_ROOT / "third_party" / "sense"
# Checkpoint / ONNX tree only. CFM+DiT+BigVGAN Python lives in DEFAULT_SENSE_SRC.
DEFAULT_SENSE_ROOT = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE")
DEFAULT_FM_CONFIG = DEFAULT_SENSE_SRC / "configs" / "SenSE_CFM_Base.yaml"
DEFAULT_FM_CKPT = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE/SenSE_Base/SenSE_CFM.safetensors")
DEFAULT_VOCODER_DIR = (
    Path("/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/bigvgan_v2_24khz_100band_256x")
)

# Oracle defaults used in SenSE scripts/oracle_token_infer.py
DEFAULT_NFE_STEP = 8
DEFAULT_CFG_STRENGTH = 0.5
# CFG null branch: legacy SenSE drops S3 tokens + noisy wav; token_only drops tokens only.
DEFAULT_CFG_NULL_MODE = "token_and_noisy"
DEFAULT_SWAY_SAMPLING_COEF = -1.0
DEFAULT_SEED = 0
DEFAULT_ODE_METHOD = "euler"
S3_SENSE_CODEBOOK_SIZE = 4096
# SenSE TextEmbedding does `text + 1` and uses embedding id 0 as filler.
# Batch padding must be -1 so padded positions become filler, not S3 code 0.
SENSE_CFM_TEXT_PAD_ID = -1

_SENSE_BOOTSTRAPPED = False


def _ensure_sense_src_on_path(sense_src: str | Path) -> Path:
    root = Path(sense_src).resolve()
    model_dir = root / "model"
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Vendored SenSE model directory not found: {model_dir}")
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


def _bootstrap_sense_inference_modules(sense_src: str | Path | None = None) -> Path:
    """Load CFM / DiT / MelSpec / BigVGAN without ``sense.model.__init__`` trainers."""
    global _SENSE_BOOTSTRAPPED
    root = _ensure_sense_src_on_path(sense_src or DEFAULT_SENSE_SRC)
    if _SENSE_BOOTSTRAPPED:
        return root

    sense_dir = root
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
    # Vendored NVIDIA BigVGAN does ``from utils import ...`` then
    # ``utils.py`` does ``from meldataset import MAX_WAV_VALUE``. The training
    # dataset module is not shipped; inference only needs the constant.
    if "meldataset" not in sys.modules:
        meldataset = types.ModuleType("meldataset")
        meldataset.MAX_WAV_VALUE = 32768.0
        sys.modules["meldataset"] = meldataset
    bigvgan_dir = model_dir / "vocoder" / "BigVGAN"
    bigvgan_str = str(bigvgan_dir)
    if bigvgan_str not in sys.path:
        sys.path.insert(0, bigvgan_str)
    _load_module_from_file(
        "sense.model.vocoder.BigVGAN.bigvgan",
        bigvgan_dir / "bigvgan.py",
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


def _as_bt(wav: torch.Tensor) -> torch.Tensor:
    """Normalize vocoder / codec output to ``[B, T]``."""
    if wav.ndim == 1:
        return wav.unsqueeze(0)
    if wav.ndim == 2:
        return wav
    if wav.ndim == 3:
        if wav.shape[1] == 1:
            return wav[:, 0, :]
        return wav.mean(dim=1)
    raise ValueError(f"Expected waveform [T], [B, T], or [B, 1, T]; got {tuple(wav.shape)}")


def _pad_time_rows(rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad ``[1, T_i]`` / ``[T_i]`` rows to ``[B, T_max]`` plus lengths."""
    if not rows:
        raise ValueError("rows must be non-empty")
    batch = [_as_bt(row) for row in rows]
    lengths = torch.tensor([int(row.shape[-1]) for row in batch], dtype=torch.long, device=batch[0].device)
    width = int(lengths.max())
    out = batch[0].new_zeros(len(batch), width)
    for i, row in enumerate(batch):
        out[i, : row.shape[-1]] = row[0, : row.shape[-1]]
    return out, lengths


def _scale_lengths(lengths: torch.Tensor, *, src_width: int, dst_width: int) -> torch.Tensor:
    if src_width <= 0:
        scaled = torch.ones_like(lengths, dtype=torch.long)
    elif int(src_width) == int(dst_width):
        scaled = lengths.long()
    else:
        scaled = (lengths.float() * float(dst_width) / float(src_width)).round().long()
    return torch.clamp(scaled, min=1, max=max(1, int(dst_width)))


def _masked_rms(wav: torch.Tensor, valid_lengths: torch.Tensor | None = None) -> torch.Tensor:
    """Per-row RMS over the valid prefix. ``wav`` is ``[B, T]``."""
    wav = wav.to(dtype=torch.float32)
    if wav.ndim != 2:
        raise ValueError(f"Expected wav [B, T] for RMS; got {tuple(wav.shape)}")
    _, width = wav.shape
    if valid_lengths is None:
        return torch.sqrt(torch.mean(torch.square(wav), dim=-1).clamp_min(1e-12))
    lengths = valid_lengths.to(device=wav.device, dtype=torch.long).reshape(wav.shape[0])
    lengths = torch.clamp(lengths, min=1, max=width)
    mask = torch.arange(width, device=wav.device).unsqueeze(0) < lengths.unsqueeze(1)
    energy = torch.sum(wav.square() * mask, dim=-1)
    counts = mask.sum(dim=-1).clamp_min(1).to(dtype=wav.dtype)
    return torch.sqrt((energy / counts).clamp_min(1e-12))


def _cfm_text_tokens(
    codes: torch.Tensor,
    code_lengths: torch.Tensor | None,
    *,
    pad_id: int = SENSE_CFM_TEXT_PAD_ID,
) -> torch.Tensor:
    """Keep valid S3 ids (including 0); convert padded positions to SenSE ``-1``."""
    tokens = codes.to(dtype=torch.long)
    if code_lengths is None:
        return tokens
    lengths = code_lengths.to(device=tokens.device, dtype=torch.long).reshape(tokens.shape[0])
    lengths = torch.clamp(lengths, min=1, max=tokens.shape[1])
    pad = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0) >= lengths.unsqueeze(1)
    return tokens.masked_fill(pad, int(pad_id))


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
        # Training checkpoints produced by the Ascend CFM runner contain a
        # small amount of trusted numpy metadata alongside the state dict.
        # PyTorch 2.6's restricted ``weights_only`` unpickler rejects that
        # metadata before we can reach ``ema_model_state_dict``.  Prefer the
        # restricted path, then fall back for these local, user-owned files.
        try:
            checkpoint = torch.load(str(path), map_location=device, weights_only=True)
        except (_pickle.UnpicklingError, RuntimeError) as exc:
            if "weights_only" not in str(exc) and "Unsupported global" not in str(exc):
                raise
            checkpoint = torch.load(str(path), map_location=device, weights_only=False)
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
    sense_root: str | Path | None = None,
    sense_src: str | Path | None = None,
    variant: str = "standard",
) -> tuple[torch.nn.Module, Any]:
    """Build CFM from yaml + checkpoint. Returns ``(model, mel_spec_cfg)``.

    Bootstraps vendored SenSE CFM modules without executing ``sense.model.__init__``
    (avoids trainer / LLM dependency cascade). ``sense_root`` is ignored (legacy
    checkpoint-tree argument); source always loads from ``third_party/sense``.
    """
    del sense_root
    _bootstrap_sense_inference_modules(sense_src)

    from omegaconf import OmegaConf
    from sense.model.cfm import CFM

    cfg = OmegaConf.load(str(config_path))
    backbone = str(cfg.model.backbone)
    if backbone != "DiT":
        raise ValueError(
            f"SenseFlowDecoder currently supports backbone='DiT' only; got {backbone!r}"
        )
    from sense.model.backbones.dit import DiT

    variant = str(variant).lower()
    if variant not in {"standard", "hotstart", "legacy_hotstart"}:
        raise ValueError(f"Unsupported CFM inference variant: {variant}")
    if variant in {"hotstart", "legacy_hotstart"}:
        hotstart_path = Path(__file__).resolve().parents[1] / "scripts" / "sense_hotstart_arch.py"
        spec = importlib.util.spec_from_file_location("sense_hotstart_arch", hotstart_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load hotstart architecture from {hotstart_path}")
        hotstart_mod = importlib.util.module_from_spec(spec)
        sys.modules["sense_hotstart_arch"] = hotstart_mod
        spec.loader.exec_module(hotstart_mod)
        model_cls = hotstart_mod.HotStartDiT if variant == "hotstart" else DiT
        cfm_cls = hotstart_mod.HotStartCFM if variant == "hotstart" else hotstart_mod.LegacyInputHotStartCFM
    else:
        model_cls = DiT
        cfm_cls = CFM
    mel_spec_cfg = cfg.model.mel_spec
    text_num_embeds = int(cfg.model.get("text_num_embeds", S3_SENSE_CODEBOOK_SIZE))
    if text_num_embeds <= 0:
        raise ValueError("CFM text_num_embeds must be positive")
    device = resolve_device(device)

    model = cfm_cls(
        transformer=model_cls(
            **cfg.model.arch,
            text_num_embeds=text_num_embeds,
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
    sense_root: str | Path | None = None,
    sense_src: str | Path | None = None,
) -> torch.nn.Module:
    del sense_root
    _bootstrap_sense_inference_modules(sense_src)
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
        device: str | torch.device = "auto",
        sample_rate: int = 24000,
        nfe_step: int = DEFAULT_NFE_STEP,
        cfg_strength: float = DEFAULT_CFG_STRENGTH,
        cfg_null_mode: str = DEFAULT_CFG_NULL_MODE,
        sway_sampling_coef: float = DEFAULT_SWAY_SAMPLING_COEF,
        seed: int | None = DEFAULT_SEED,
        ode_method: str = DEFAULT_ODE_METHOD,
        match_rms: bool = True,
        fm_model: torch.nn.Module | None = None,
        vocoder: torch.nn.Module | None = None,
        mel_spec: torch.nn.Module | None = None,
        mel_spec_cfg: Any | None = None,
        fm_variant: str = "standard",
    ):
        self.device = resolve_device(device)
        self.sample_rate = int(sample_rate)
        self.nfe_step = int(nfe_step)
        self.cfg_strength = float(cfg_strength)
        if cfg_null_mode not in ("token_and_noisy", "token_only"):
            raise ValueError(
                f"Unknown cfg_null_mode={cfg_null_mode!r}; expected "
                "'token_and_noisy' or 'token_only'"
            )
        self.cfg_null_mode = str(cfg_null_mode)
        self.sway_sampling_coef = float(sway_sampling_coef)
        self.seed = seed
        self.match_rms = bool(match_rms)
        self.fm_variant = str(fm_variant).lower()
        if self.fm_variant not in {"standard", "hotstart", "legacy_hotstart"}:
            raise ValueError(f"Unsupported CFM inference variant: {self.fm_variant}")
        self.sense_ckpt_root = Path(sense_root) if sense_root is not None else DEFAULT_SENSE_ROOT
        self._resamplers: dict[tuple[int, int], Any] = {}

        if fm_model is None or vocoder is None or mel_spec is None:
            _bootstrap_sense_inference_modules()
            if fm_model is None or mel_spec_cfg is None:
                fm_model, mel_spec_cfg = load_sense_cfm(
                    config_path=fm_config_path,
                    ckpt_path=fm_ckpt_path,
                    device=self.device,
                    ode_method=ode_method,
                    variant=self.fm_variant,
                )
            if vocoder is None:
                vocoder = load_bigvgan_vocoder(
                    local_path=vocoder_path,
                    device=self.device,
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
        # Optional inference-only hook for controlled Mel-condition ablations.
        # The production path leaves this as None.
        self.condition_mel_transform = None
        if self.sample_rate != self.cfm_sample_rate:
            raise ValueError(
                f"SenseFlowDecoder sample_rate={self.sample_rate} must match CFM "
                f"target_sample_rate={self.cfm_sample_rate}"
            )

        self.fm_model.eval()
        self.vocoder.eval()
        self.mel_spec.eval()

    def _get_resampler(self, source_rate: int) -> Any | None:
        if source_rate == self.cfm_sample_rate:
            return None
        key = (source_rate, self.cfm_sample_rate)
        resampler = self._resamplers.get(key)
        if resampler is None:
            if self.device.type == "npu":
                from enhance_dream.npu_spectral import NPUResampler

                resampler = NPUResampler(source_rate, self.cfm_sample_rate, self.device)
            else:
                resampler = torchaudio.transforms.Resample(source_rate, self.cfm_sample_rate).to(
                    self.device
                )
            self._resamplers[key] = resampler
        return resampler

    def _prepare_condition(
        self,
        condition_wav: torch.Tensor,
        condition_sample_rate: int | None,
        valid_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(noisy_mel [B, N, D], target_rms [B], wav_valid [B], mel_lens [B])``.

        ``valid_lengths`` are sample counts at ``condition_sample_rate``. RMS and
        mel durations use the resampled valid prefix, never batch padding.
        """
        wav = _as_mono_batch(condition_wav).to(self.device, dtype=torch.float32)
        src_sr = int(condition_sample_rate or self.sample_rate)
        src_width = int(wav.shape[-1])
        if valid_lengths is None:
            wav_valid = torch.full((wav.shape[0],), src_width, device=self.device, dtype=torch.long)
        else:
            wav_valid = valid_lengths.to(device=self.device, dtype=torch.long).reshape(wav.shape[0])
            wav_valid = torch.clamp(wav_valid, min=1, max=src_width)

        resampler = self._get_resampler(src_sr)
        if resampler is not None:
            wav = resampler(wav)
            wav_valid = _scale_lengths(wav_valid, src_width=src_width, dst_width=int(wav.shape[-1]))

        target_rms = _masked_rms(wav, wav_valid)
        # MelSpec expects [B, T] → [B, n_mel, frames]; CFM wants [B, frames, n_mel].
        noisy_mel = self.mel_spec(wav).permute(0, 2, 1).to(self.device)
        mel_lens = _scale_lengths(
            wav_valid,
            src_width=int(wav.shape[-1]),
            dst_width=int(noisy_mel.shape[1]),
        )
        transform = getattr(self, "condition_mel_transform", None)
        if transform is not None:
            noisy_mel = transform(noisy_mel, mel_lens)
            if noisy_mel.shape != (wav.shape[0], noisy_mel.shape[1], self.mel_spec_cfg.n_mel_channels):
                raise ValueError(
                    f"condition_mel_transform changed invalid shape: {tuple(noisy_mel.shape)}"
                )
        return noisy_mel, target_rms, wav_valid, mel_lens

    def _vocode(self, generated_mel: torch.Tensor) -> torch.Tensor:
        # generated: [B, frames, n_mel] → BigVGAN wants [B, n_mel, frames]
        mel = generated_mel.permute(0, 2, 1).to(torch.float32)
        if self.mel_spec_type == "vocos":
            wave = self.vocoder.decode(mel)
        else:
            wave = self.vocoder(mel)
        return _as_bt(wave)

    def _cfm_sample(
        self,
        *,
        cond: torch.Tensor,
        text: torch.Tensor,
        duration: torch.Tensor,
    ) -> torch.Tensor:
        if self.fm_variant in {"hotstart", "legacy_hotstart"}:
            generated, _ = self.fm_model.sample(
                noisy_inp=cond,
                text=text,
                duration=duration,
                lens=duration,
                steps=self.nfe_step,
                cfg_strength=self.cfg_strength,
                seed=self.seed,
                no_token=False,
            )
            return generated
        generated, _ = self.fm_model.sample(
            cond=cond,
            cond_noisy=cond,
            text=text,
            duration=duration,
            lens=torch.zeros(cond.shape[0], device=self.device, dtype=torch.long),
            steps=self.nfe_step,
            cfg_strength=self.cfg_strength,
            sway_sampling_coef=self.sway_sampling_coef,
            no_ref_audio=True,
            no_noisy_audio=False,
            no_token=False,
            seed=self.seed,
            cfg_null_mode=self.cfg_null_mode,
        )
        return generated

    def _sample_and_vocode(
        self,
        noisy_mel: torch.Tensor,
        tokens: torch.Tensor,
        mel_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CFM + vocode using each row's valid span.

        Mixed-length batches are decoded per row so:

        * SenSE ``sample()`` cannot expand short clips to the padded batch width
          (historically it overwrote ``duration`` with ``noisy_cond_seq_len``);
        * DiT conv / vocoder receptive fields never see padded frames.
        Uniform-length paths stay fully batched.
        """
        batch, n_frames, _ = noisy_mel.shape
        mel_lens = mel_lens.to(device=self.device, dtype=torch.long).reshape(batch)
        mel_lens = torch.clamp(mel_lens, min=1, max=n_frames)
        n_max = int(mel_lens.max())
        if n_max < n_frames:
            noisy_mel = noisy_mel[:, :n_max]

        uniform = bool(int(mel_lens.min()) == int(mel_lens.max()))
        if uniform:
            generated = self._cfm_sample(cond=noisy_mel, text=tokens, duration=mel_lens)
            frames = int(mel_lens[0])
            wave = self._vocode(generated[:, :frames] if generated.shape[1] > frames else generated)
            return wave, torch.full((batch,), int(wave.shape[-1]), device=wave.device, dtype=torch.long)

        waves: list[torch.Tensor] = []
        for i in range(batch):
            n = int(mel_lens[i])
            generated = self._cfm_sample(
                cond=noisy_mel[i : i + 1, :n],
                text=tokens[i : i + 1],
                duration=mel_lens[i : i + 1],
            )
            gen_frames = min(int(generated.shape[1]), n)
            waves.append(self._vocode(generated[:, :gen_frames]))
        return _pad_time_rows(waves)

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

        noisy_mel, target_rms, _wav_valid, mel_lens = self._prepare_condition(
            condition_wav,
            condition_sample_rate,
            valid_lengths=valid_lengths,
        )
        batch = codes.shape[0]
        if noisy_mel.shape[0] != batch:
            raise ValueError(
                f"Batch mismatch: codes B={batch} vs condition_wav B={noisy_mel.shape[0]}"
            )

        tokens = _cfm_text_tokens(codes.to(self.device, dtype=torch.long), code_lengths)
        wave, wave_valid = self._sample_and_vocode(noisy_mel, tokens, mel_lens)
        if self.match_rms:
            gen_rms = _masked_rms(wave, wave_valid)
            wave = wave / gen_rms.unsqueeze(-1) * target_rms.to(device=wave.device).unsqueeze(-1)
        return wave.cpu() if wave.device.type != "cpu" else wave
