from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torchaudio.functional as AF
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from torch.optim import AdamW


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROMPT_LIBRARY = PROJECT_ROOT / "online_degrade_pairs" / "prompt_library.json"
DEFAULT_ASR_PROMPT_LIBRARY = PROJECT_ROOT / "online_degrade_pairs" / "asr_prompt_library.json"
WAVTOKENIZER_ROOT_CANDIDATES = (
    PROJECT_ROOT / "third_party" / "wavtokenizer",
)
for path in (PROJECT_ROOT, *WAVTOKENIZER_ROOT_CANDIDATES):
    path_str = str(path)
    if path.exists() and path_str not in sys.path:
        sys.path.insert(0, path_str)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Enhance-Dream with online clean/degraded audio pairs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=None, help="Optional YAML config. CLI arguments override config values.")

    data = parser.add_argument_group("data")
    data.add_argument("--data-config", default=None, help="Optional YAML with clean_sources / noise_sources / rir_sources.")
    data.add_argument("--clean-audio", nargs="+", default=None, help="Clean audio file(s) or directory/directories.")
    data.add_argument("--noise-audio", nargs="*", default=None, help="Optional noise file(s) or directory/directories.")
    data.add_argument("--rir-audio", nargs="*", default=None, help="Optional RIR file(s) or directory/directories.")
    data.add_argument("--clean-sources", default=None, help="Weighted clean sources list (usually from --data-config / YAML).")
    data.add_argument("--asr-sources", default=None, help="Weighted ASR manifest sources list (usually from --data-config / YAML).")
    data.add_argument("--asr-probability", type=float, default=0.0, help="Per-sample probability of drawing the auxiliary ASR task. 0 disables ASR.")
    data.add_argument("--asr-max-seconds", type=float, default=15.0, help="Maximum complete ASR utterance duration; overlong manifest rows are filtered online.")
    data.add_argument("--asr-min-seconds", type=float, default=0.1)
    data.add_argument("--asr-length-bucket-boundaries-sec", type=float, nargs="*", default=(3.0, 6.0, 10.0, 15.0))
    data.add_argument("--asr-written-probability", type=float, default=0.5)
    data.add_argument("--asr-prompt-library", default=str(DEFAULT_ASR_PROMPT_LIBRARY))
    data.add_argument("--asr-language-prompt-probability", type=float, default=0.5)
    data.add_argument("--noise-sources", default=None, help="Weighted noise sources list (usually from --data-config / YAML).")
    data.add_argument("--rir-sources", default=None, help="Weighted RIR sources list (usually from --data-config / YAML).")
    data.add_argument("--samples-per-epoch", type=int, default=None, help="Draw tickets per epoch for weighted clean mixture.")
    data.add_argument("--sample-rate", type=int, default=24000, help="Source/condition sample rate used by the dataloader, degrader, and Mel encoder (prefer matching codec_sample_rate).")
    data.add_argument("--codec-sample-rate", type=int, default=24000, help="WavTokenizer target sample rate for clean code extraction.")
    data.add_argument(
        "--seconds",
        type=float,
        default=4.0,
        help="Fixed crop seconds, or max utterance seconds when --variable-length is set (default max 30).",
    )
    data.add_argument(
        "--variable-length",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train on full utterances up to --seconds (default 30s when enabled via CLI); pad within batch.",
    )
    data.add_argument(
        "--length-bucketing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="With --variable-length, sample each batch from one duration bucket (requires duration_index_dir).",
    )
    data.add_argument(
        "--length-bucket-boundaries-sec",
        type=float,
        nargs="*",
        default=None,
        help="Bucket edges in seconds, e.g. 3 10 20 30. Top edge should match --seconds.",
    )
    data.add_argument(
        "--duration-index-dir",
        default="configs/duration_index",
        help="Directory of <source>.durations.json from scripts/scan_utterance_durations.py.",
    )
    data.add_argument("--audio-channels", type=int, default=1, choices=(1, 2))
    data.add_argument("--batch-size", type=int, default=2)
    data.add_argument("--num-workers", type=int, default=4)
    data.add_argument("--no-random-crop", action="store_true")
    data.add_argument("--no-normalize", action="store_true")
    data.add_argument("--no-pin-memory", action="store_true")
    data.add_argument("--keep-last-batch", action="store_true")
    data.add_argument("--prompt-library", default=str(DEFAULT_PROMPT_LIBRARY))
    data.add_argument("--prompt-dropout", type=float, default=0.1)
    data.add_argument("--prompt-generic-prob", type=float, default=0.1)
    data.add_argument("--prompt-alt-prob", type=float, default=0.25)
    data.add_argument("--prompt-professional-prob", type=float, default=0.2)
    data.add_argument("--prompt-scene-prob", type=float, default=0.7)
    data.add_argument("--no-text-prompt", action="store_true")
    data.add_argument("--valid-clean-audio", nargs="*", default=None, help="Optional validation clean audio directory/directories.")
    data.add_argument("--valid-every", type=int, default=0, help="Run lightweight validation every N optimizer steps. 0 disables validation.")
    data.add_argument("--valid-batches", type=int, default=8, help="Number of validation batches per validation run.")
    data.add_argument("--valid-batch-size", type=int, default=None, help="Validation per-device batch size. Defaults to --batch-size.")
    data.add_argument("--valid-num-workers", type=int, default=2)
    data.add_argument("--valid-mask-ratio", type=float, default=0.95, help="Fixed validation mask ratio for teacher-forced masked-token validation.")
    data.add_argument("--valid-mask-ratios", type=float, nargs="*", default=None, help="Optional mask ratios evaluated in round-robin order; reports a separate metric group per ratio.")

    degrade = parser.add_argument_group("online degradation")
    degrade.add_argument("--degradation-pipeline", choices=("v1", "v2"), default="v1")
    degrade.add_argument("--degradation-config", default=None, help="V2 scene-policy YAML; required for degradation_pipeline=v2.")
    degrade.add_argument("--degradation-seed", type=int, default=42, help="Stable seed used by frozen V2 validation plans.")
    degrade.add_argument("--noise-prob", type=float, default=0.9)
    degrade.add_argument("--reverb-prob", type=float, default=0.5)
    degrade.add_argument(
        "--reverb-loudness-match",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Match RMS before/after RIR convolution so raw RIR file gain does not create near-silent conditions.",
    )
    degrade.add_argument("--clip-prob", type=float, default=0.5)
    degrade.add_argument("--lowpass-prob", type=float, default=0.25)
    degrade.add_argument("--downsample-prob", type=float, default=0.25)
    degrade.add_argument("--dynamic-eq-prob", type=float, default=0.5)
    degrade.add_argument("--codec-prob", type=float, default=0.0)
    degrade.add_argument("--packet-loss-prob", type=float, default=0.0)
    degrade.add_argument("--microphone-prob", type=float, default=0.0)
    degrade.add_argument("--snr-min", type=float, default=-5.0)
    degrade.add_argument("--snr-max", type=float, default=20.0)
    degrade.add_argument("--clip-min", type=float, default=0.06)
    degrade.add_argument("--clip-max", type=float, default=0.9)
    degrade.add_argument("--max-degradations", type=int, default=0, help="Maximum number of degradation effects per sample. 0 means unlimited.")
    degrade.add_argument("--lowpass-cutoffs", type=int, nargs="*", default=(1000, 2000, 4000, 8000, 12000, 16000))
    degrade.add_argument("--downsample-rates", type=int, nargs="*", default=(2000, 4000, 8000, 12000, 16000, 24000, 32000))
    degrade.add_argument("--codec-profiles", nargs="*", default=("mp3_24k", "opus_16k", "mulaw_8k", "pcm_6bit_16k"))
    degrade.add_argument("--packet-loss-rate-min", type=float, default=0.02)
    degrade.add_argument("--packet-loss-rate-max", type=float, default=0.12)
    degrade.add_argument("--packet-duration-ms", type=int, default=20)
    degrade.add_argument("--packet-max-burst", type=int, default=4)
    degrade.add_argument("--packet-fade-ms", type=float, default=1.0)
    degrade.add_argument("--microphone-highpass-cutoffs", type=int, nargs="*", default=(60, 100, 150, 250))
    degrade.add_argument("--microphone-lowpass-cutoffs", type=int, nargs="*", default=(3500, 5000, 8000, 12000, 16000))

    model = parser.add_argument_group("model")
    model.add_argument(
        "--audio-backend",
        choices=("wavtokenizer", "s3_sense"),
        default="wavtokenizer",
        help="Audio target/decode backend: wavtokenizer (default) or s3_sense (S3 + SenSE CFM).",
    )
    model.add_argument("--wavtokenizer-config", default=None)
    model.add_argument("--wavtokenizer-ckpt", default=None)
    model.add_argument("--wavtokenizer-bandwidth-id", type=int, default=0)
    model.add_argument("--audio-token-rate", type=float, default=None, help="Discrete audio token rate (Hz). Defaults: 75 wavtokenizer / 50 s3_sense.")
    model.add_argument("--s3tokenizer-model-name", default=None)
    model.add_argument("--s3tokenizer-download-root", default=None)
    model.add_argument("--sense-root", default=None)
    model.add_argument("--sense-fm-config", default=None)
    model.add_argument("--sense-fm-ckpt", default=None)
    model.add_argument("--sense-vocoder-path", default=None)
    model.add_argument("--sense-nfe-step", type=int, default=8)
    model.add_argument("--sense-cfg-strength", type=float, default=0.5)
    model.add_argument(
        "--sense-cfg-null-mode",
        choices=("token_and_noisy", "token_only"),
        default="token_and_noisy",
        help=(
            "SenSE CFM CFG null branch: drop S3 tokens+noisy (legacy) or tokens only "
            "(keep noisy wav)."
        ),
    )
    model.add_argument("--sense-sway-sampling-coef", type=float, default=-1.0)
    model.add_argument("--sense-seed", type=int, default=0)
    model.add_argument(
        "--sense-output-sample-rate",
        type=int,
        default=24000,
        help="SenSE CFM/BigVGAN waveform rate, independent of the model input rate.",
    )
    model.add_argument(
        "--sense-match-rms",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Match generated RMS to noisy condition when decoding with SenSE CFM.",
    )
    model.add_argument(
        "--sense-load-decoder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load SenSE CFM+BigVGAN. Training forces this off; enable for decode/infer.",
    )
    model.add_argument("--dream-path", default=None)
    model.add_argument("--model-arch", choices=("dream_lora", "native_audio_dlm", "mot_gse"), default="dream_lora")
    model.add_argument("--qwen-path", default=None)
    model.add_argument("--ntp-loss-weight", type=float, default=1.0)
    model.add_argument("--flow-loss-weight", type=float, default=1.0)
    model.add_argument("--flow-mode", choices=("gaussian", "noisy_bridge"), default="gaussian")
    model.add_argument("--mot-probe-every", type=int, default=0,
                       help="ODE diagnostic on a fixed training example with oracle S3; 0 disables.")
    model.add_argument("--mot-probe-steps", type=int, default=8)
    model.add_argument("--expected-global-batch", type=int, default=0)
    model.add_argument("--native-hidden-size", type=int, default=768)
    model.add_argument("--native-num-layers", type=int, default=12)
    model.add_argument("--native-num-attention-heads", type=int, default=12)
    model.add_argument("--native-num-key-value-heads", type=int, default=4)
    model.add_argument("--native-intermediate-size", type=int, default=3200)
    model.add_argument("--native-rope-theta", type=float, default=1000000.0)
    model.add_argument("--native-attention-dropout", type=float, default=0.0)
    model.add_argument("--target-trainable-params", type=int, default=0, help="If positive, fail unless trainable parameter count is within --target-param-tolerance.")
    model.add_argument("--target-param-tolerance", type=float, default=0.01)
    model.add_argument("--wavlm-path", default="microsoft/wavlm-base-plus")
    model.add_argument("--wavlm-sample-rate", type=int, default=16000)
    model.add_argument("--wavlm-layer-weighting", action=argparse.BooleanOptionalAction, default=False)
    model.add_argument("--wavlm-layer-weighting-init", choices=("uniform", "last"), default="uniform")
    model.add_argument(
        "--whisper-path",
        default=None,
        help="Local OpenAI Whisper large-v3 .pt checkpoint; never downloaded implicitly.",
    )
    model.add_argument("--whisper-sample-rate", type=int, default=16000)
    model.add_argument("--whisper-layer-weighting", action=argparse.BooleanOptionalAction, default=False)
    model.add_argument("--whisper-layer-weighting-init", choices=("uniform", "last"), default="uniform")
    model.add_argument(
        "--condition-mode",
        choices=("mel", "wavlm", "mel_wavlm", "semantic", "mel_semantic"),
        default="mel_wavlm",
    )
    model.add_argument("--semantic-backbone", choices=("wavlm", "whisper", "spear", "none"), default="wavlm")
    model.add_argument("--fusion-mode", choices=("gated_mlp", "concat_mlp", "sum", "transformer"), default="gated_mlp")
    model.add_argument(
        "--condition-time-mode",
        choices=("target", "fixed_rate", "wavlm_native", "semantic_native"),
        default="target",
        help="Condition prefix timeline: target follows target-token length, fixed_rate uses --condition-rate-hz, and *_native keeps the semantic encoder's native frame count.",
    )
    model.add_argument("--condition-rate-hz", type=float, default=50.0)
    model.add_argument("--fusion-hidden-size", type=int, default=1024)
    model.add_argument("--fusion-num-layers", type=int, default=2)
    model.add_argument("--fusion-num-heads", type=int, default=8)
    model.add_argument("--fusion-ffn-size", type=int, default=4096)
    model.add_argument("--condition-dropout", type=float, default=0.0)
    model.add_argument("--mel-n-fft", type=int, default=1024)
    model.add_argument("--mel-hop-length", type=int, default=480)
    model.add_argument("--mel-n-mels", type=int, default=128)
    model.add_argument("--audio-codebook-size", type=int, default=4096)
    model.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    model.add_argument("--trainable-param-dtype", choices=("model", "float32"), default="model")
    model.add_argument(
        "--train-mode",
        choices=("projector", "lora", "all"),
        default="lora",
        help="projector freezes Dream except embeddings/audio head and condition encoder; lora trains Dream with PEFT LoRA; all trains Dream except frozen feature extractors and the original text output head.",
    )
    model.add_argument("--gradient-checkpointing", action="store_true")
    model.add_argument(
        "--train-dream-input-embeddings",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train the full Dream input embedding table. Disabled by default to avoid hundreds of millions of optimizer-state parameters.",
    )
    model.add_argument("--lora-r", type=int, default=16)
    model.add_argument("--lora-alpha", type=int, default=32)
    model.add_argument("--lora-dropout", type=float, default=0.05)
    model.add_argument(
        "--lora-target-modules",
        default="all-linear",
        help="PEFT LoRA target_modules. Use 'all-linear' or a comma-separated list such as q_proj,v_proj.",
    )

    train = parser.add_argument_group("training")
    train.add_argument("--output-dir", default="runs/enhance_dream")
    train.add_argument("--run-name", default=None)
    train.add_argument("--resume", default=None, help="Path to a checkpoint produced by this script.")
    train.add_argument("--max-steps", type=int, default=1000)
    train.add_argument("--lr", type=float, default=1e-5)
    train.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    train.add_argument("--lr-schedule-start-step", type=int, default=0, help="Absolute step treated as step zero by the LR schedule; use the resume step for a new training stage.")
    train.add_argument("--warmup-steps", type=int, default=0)
    train.add_argument("--min-lr-ratio", type=float, default=0.1)
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.95))
    train.add_argument(
        "--optimizer-foreach",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use PyTorch foreach AdamW kernels. Disable to reduce optimizer-step peak memory on tight GPUs.",
    )
    train.add_argument("--grad-accum-steps", type=int, default=1)
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--mask-ratio-min", type=float, default=0.15)
    train.add_argument("--mask-ratio-max", type=float, default=0.95)
    train.add_argument("--mask-full-prob", type=float, default=0.0, help="Probability of training with fully masked target tokens to match inference-time generation.")
    train.add_argument("--mask-schedule", choices=("uniform", "cosine"), default="cosine")
    train.add_argument("--mask-pattern", choices=("random", "span", "mixed"), default="mixed")
    train.add_argument("--span-mask-min", type=int, default=5)
    train.add_argument("--span-mask-max", type=int, default=50)
    train.add_argument("--asr-mask-ratio", type=float, default=1.0, help="Transcript mask ratio for auxiliary ASR; keep at 1.0 for the first version.")
    train.add_argument("--log-every", type=int, default=10)
    train.add_argument("--save-every", type=int, default=500)
    train.add_argument("--progress-every", type=int, default=0, help="Print lightweight micro-batch progress every N dataloader batches before optimizer steps. 0 disables it.")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--allow-cpu", action="store_true", help="Allow training on CPU. This is only for debugging tiny models; Dream-7B is not practical on CPU.")
    train.add_argument("--compile", action="store_true")
    train.add_argument("--mixed-precision", choices=("no", "fp16", "bf16"), default="no")
    train.add_argument("--ddp-timeout-minutes", type=int, default=60, help="Distributed process-group timeout. Large checkpoints can take a long time to load on all ranks.")
    train.add_argument("--ddp-init-sync", action=argparse.BooleanOptionalAction, default=False, help="Let DDP verify/broadcast parameters at construction time. Disabled by default because large frozen Dream replicas can trip NCCL on some multi-GPU hosts; ranks use identical model-init seeds instead.")
    train.add_argument("--debug-parameters", action="store_true", help="Print per-rank parameter diagnostics before accelerator.prepare().")

    logging = parser.add_argument_group("logging")
    logging.add_argument("--report-to", choices=("none", "wandb", "tensorboard", "all"), default="none")
    logging.add_argument("--wandb-project", default="dream-gsr")
    logging.add_argument("--wandb-entity", default=None)
    logging.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    logging.add_argument("--wandb-tags", nargs="*", default=None)

    return parser


def _flatten_config(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in config.items():
        key = str(key).replace("-", "_")
        dest = f"{prefix}_{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(_flatten_config(value, dest if prefix else ""))
        else:
            flattened[dest] = value
    return flattened


def _expand_config_value(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [_expand_config_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_config_value(item) for key, item in value.items()}
    return value


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("YAML configs require pyyaml. Install it with `pip install pyyaml`.") from exc
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config must be a YAML mapping, got {type(loaded).__name__}: {path}")
    return loaded


def _resolve_config_path(path_like: str | Path, anchor: Path) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path
    candidates = [anchor / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return (anchor / path).resolve()


def _load_data_config_mapping(path: Path) -> dict[str, Any]:
    loaded = _load_yaml_mapping(path)
    extends = loaded.pop("extends", None)
    if not extends:
        return _expand_config_value(loaded)
    base_path = _resolve_config_path(extends, path.parent)
    return {
        **_load_data_config_mapping(base_path),
        **_expand_config_value(loaded),
    }


def _load_config_defaults(config_path: str | None, parser: argparse.ArgumentParser) -> dict[str, Any]:
    if config_path is None:
        return {}

    path = Path(config_path).expanduser()
    loaded = _load_yaml_mapping(path)

    base_defaults: dict[str, Any] = {}
    extends = loaded.pop("extends", None)
    if extends:
        base_path = _resolve_config_path(extends, path.parent)
        base_defaults = _load_config_defaults(str(base_path), parser)

    data_config = loaded.pop("data_config", None)
    data_defaults: dict[str, Any] = {}
    if data_config:
        data_path = _resolve_config_path(data_config, path.parent)
        data_loaded = _load_data_config_mapping(data_path)
        # Keep nested source lists intact; do not flatten list[dict].
        data_defaults = dict(data_loaded)
        data_defaults["data_config"] = str(data_path)

    merged = {**base_defaults, **_flatten_config(_expand_config_value(loaded)), **data_defaults}
    # Explicit top-level data keys in the main config win over data_config.
    for key in ("clean_sources", "asr_sources", "noise_sources", "rir_sources", "samples_per_epoch"):
        if key in loaded:
            merged[key] = _expand_config_value(loaded[key])

    known_dests = {action.dest for action in parser._actions}
    unknown = sorted(key for key in merged if key not in known_dests)
    if unknown:
        raise ValueError(f"Unknown config key(s) in {path}: {', '.join(unknown)}")
    return merged


def parse_args() -> argparse.Namespace:
    parser = _build_parser()
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None)
    config_args, _ = config_parser.parse_known_args()

    config_defaults = _load_config_defaults(config_args.config, parser)
    if config_defaults:
        parser.set_defaults(**config_defaults)

    args = parser.parse_args()
    if args.variable_length and "--variable-length" in sys.argv and "--seconds" not in sys.argv:
        # CLI switch alone: use 30s max unless the user also passed --seconds.
        args.seconds = 30.0
    if args.length_bucketing and not args.variable_length:
        parser.error("--length-bucketing requires --variable-length")
    if not args.clean_audio and not args.clean_sources:
        parser.error("missing required clean data: provide --clean-audio or clean_sources via --data-config/--config.")
    if not 0.0 <= args.asr_probability < 1.0:
        parser.error("--asr-probability must be in [0, 1)")
    if args.asr_probability > 0:
        if not args.asr_sources:
            parser.error("--asr-probability > 0 requires asr_sources")
        if not args.clean_sources:
            parser.error("mixed SE/ASR training currently requires clean_sources")
        if args.samples_per_epoch is None:
            parser.error("mixed SE/ASR training requires samples_per_epoch")
        if not args.variable_length:
            parser.error("mixed SE/ASR training requires --variable-length")
        if args.model_arch != "dream_lora":
            parser.error("auxiliary ASR is only supported by --model-arch dream_lora")
        if not 0.0 < args.asr_mask_ratio <= 1.0:
            parser.error("--asr-mask-ratio must be in (0, 1]")
    backend = str(getattr(args, "audio_backend", "wavtokenizer") or "wavtokenizer").strip().lower()
    if args.model_arch == "mot_gse":
        if (backend != "s3_sense" or not args.qwen_path or args.audio_codebook_size != 4096
                or args.s3tokenizer_model_name != "speech_tokenizer_v1"):
            parser.error("MoT GSE requires --qwen-path and S3 v1 (s3_sense, 4096 codes)")
        if args.train_mode != "all":
            parser.error("MoT GSE currently uses --train-mode all")
        if min(args.ntp_loss_weight, args.flow_loss_weight) <= 0:
            parser.error("MoT GSE requires positive NTP and flow loss weights")
        if args.mot_probe_every < 0 or args.mot_probe_steps < 1:
            parser.error("Invalid MoT probe interval or solver step count")
        args.no_text_prompt = True
    required = [
        ("--dream-path", args.dream_path if args.model_arch == "dream_lora" else True),
    ]
    if backend == "wavtokenizer":
        required.extend(
            [
                ("--wavtokenizer-config", args.wavtokenizer_config),
                ("--wavtokenizer-ckpt", args.wavtokenizer_ckpt),
            ]
        )
    elif backend == "s3_sense":
        if args.audio_token_rate is None:
            args.audio_token_rate = 50.0
    else:
        parser.error(f"unsupported --audio-backend={backend!r}")
    if backend == "wavtokenizer" and args.audio_token_rate is None:
        args.audio_token_rate = 75.0

    missing = [flag for flag, value in required if not value]
    if missing:
        parser.error(f"missing required argument(s): {', '.join(missing)}. Provide them on CLI or in --config.")

    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)




def patch_ddp_init_sync(disable: bool) -> None:
    if not disable:
        return
    try:
        import torch.nn.parallel.distributed as ddp_module
    except Exception:
        return
    ddp_cls = ddp_module.DistributedDataParallel
    if getattr(ddp_cls.__init__, "_dream_gsr_init_sync_patch", False):
        return
    original_init = ddp_cls.__init__

    def patched_init(self, *args, **kwargs):
        kwargs.setdefault("init_sync", False)
        return original_init(self, *args, **kwargs)

    patched_init._dream_gsr_init_sync_patch = True
    ddp_cls.__init__ = patched_init


def torch_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def _set_module_trainable(module: torch.nn.Module | None, trainable: bool) -> None:
    if module is None:
        return
    for param in module.parameters():
        param.requires_grad_(trainable)


def _enable_audio_io_params(model: torch.nn.Module, train_dream_input_embeddings: bool = False) -> None:
    embeddings = model.model.get_input_embeddings()
    _set_module_trainable(embeddings, train_dream_input_embeddings)
    _set_module_trainable(getattr(model, "audio_input_embeddings", None), True)
    _set_module_trainable(getattr(model, "custom_input_embeddings", None), True)
    _set_module_trainable(model.audio_output_head, True)


def _enable_condition_encoder(model: torch.nn.Module) -> None:
    _set_module_trainable(model.condition_encoder, True)
    model.condition_encoder.freeze_feature_extractors()


def _freeze_text_output_head(model: torch.nn.Module) -> None:
    if hasattr(model.model, "get_output_embeddings"):
        output_embeddings = model.model.get_output_embeddings()
        _set_module_trainable(output_embeddings, False)


def _parse_lora_target_modules(value: str) -> str | list[str]:
    value = value.strip()
    if value == "all-linear":
        return value
    return [item.strip() for item in value.split(",") if item.strip()]


def apply_lora_to_dream(model: torch.nn.Module, args: argparse.Namespace) -> None:
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise RuntimeError(
            "LoRA training requires peft. Install it with `pip install peft` or reinstall requirements.txt."
        ) from exc

    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=_parse_lora_target_modules(args.lora_target_modules),
    )
    model.model = get_peft_model(model.model, config)


def freeze_for_train_mode(model: torch.nn.Module, train_mode: str, args: argparse.Namespace) -> None:
    if getattr(model, "is_audio_only", False):
        _set_module_trainable(model, True)
        model.condition_encoder.freeze_feature_extractors()
        return
    _enable_condition_encoder(model)
    _set_module_trainable(model.audio_output_head, True)

    if train_mode == "all":
        _set_module_trainable(model.model, True)
        _enable_condition_encoder(model)
        _set_module_trainable(model.audio_output_head, True)
        _freeze_text_output_head(model)
        return

    _set_module_trainable(model.model, False)

    if train_mode == "lora":
        apply_lora_to_dream(model, args)

    _enable_condition_encoder(model)
    _enable_audio_io_params(model, train_dream_input_embeddings=args.train_dream_input_embeddings)
    _freeze_text_output_head(model)


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total, trainable


def trainable_dtype_summary(model: torch.nn.Module) -> dict[str, int]:
    summary: dict[str, int] = {}
    for param in model.parameters():
        if param.requires_grad:
            key = str(param.dtype).replace("torch.", "")
            summary[key] = summary.get(key, 0) + param.numel()
    return summary


def wavlm_layer_weight_metrics(model: torch.nn.Module) -> dict[str, float]:
    """Return diagnostics for an enabled frozen semantic-backbone layer mix."""
    while hasattr(model, "module"):
        model = model.module
    model = getattr(model, "_orig_mod", model)
    condition_encoder = getattr(model, "condition_encoder", None)
    semantic_encoder = getattr(condition_encoder, "semantic_encoder", None)
    layer_mix = getattr(semantic_encoder, "layer_mix", None)
    if layer_mix is None:
        return {}
    backbone = str(getattr(condition_encoder, "semantic_backbone", "wavlm"))
    prefix = f"condition/{backbone}_layer_weight"
    with torch.no_grad():
        weights = layer_mix.normalized_weights().detach().float().cpu()
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum()
    metrics = {
        f"{prefix}_entropy": float(entropy),
        f"{prefix}_max": float(weights.max()),
        f"{prefix}_argmax": float(weights.argmax() + 1),
    }
    metrics.update({
        f"{prefix}_{index + 1:02d}": float(weight)
        for index, weight in enumerate(weights)
    })
    return metrics


def cast_trainable_parameters(model: torch.nn.Module, dtype: torch.dtype) -> None:
    for param in model.parameters():
        if param.requires_grad and param.dtype != dtype:
            param.data = param.data.to(dtype=dtype)


def count_parameters_by_top_module(model: torch.nn.Module) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for name, param in model.named_parameters():
        top_name = name.split(".", 1)[0]
        bucket = summary.setdefault(top_name, {"total": 0, "trainable": 0})
        bucket["total"] += param.numel()
        if param.requires_grad:
            bucket["trainable"] += param.numel()
    return summary


def build_enhancer(args: argparse.Namespace, device_map=None) -> torch.nn.Module:
    common = dict(
        wavlm_path=args.wavlm_path, wavlm_sample_rate=args.wavlm_sample_rate,
        wavlm_layer_weighting=args.wavlm_layer_weighting,
        wavlm_layer_weighting_init=args.wavlm_layer_weighting_init,
        whisper_path=args.whisper_path, whisper_sample_rate=args.whisper_sample_rate,
        whisper_layer_weighting=args.whisper_layer_weighting,
        whisper_layer_weighting_init=args.whisper_layer_weighting_init,
        audio_codebook_size=args.audio_codebook_size, condition_mode=args.condition_mode,
        semantic_backbone=args.semantic_backbone, fusion_mode=args.fusion_mode,
        condition_time_mode=args.condition_time_mode, condition_rate_hz=args.condition_rate_hz,
        fusion_hidden_size=args.fusion_hidden_size, fusion_num_layers=args.fusion_num_layers,
        fusion_num_heads=args.fusion_num_heads, fusion_ffn_size=args.fusion_ffn_size,
        condition_dropout=args.condition_dropout, sample_rate=args.sample_rate,
        mel_n_fft=args.mel_n_fft, mel_hop_length=args.mel_hop_length, mel_n_mels=args.mel_n_mels,
        torch_dtype=torch_dtype(args.dtype),
    )
    if args.model_arch == "mot_gse":
        from enhance_dream.mot_gse import MoTGSE
        common.pop("audio_codebook_size")
        dtype = common.pop("torch_dtype")
        return MoTGSE(qwen_path=args.qwen_path, condition_kwargs=common, torch_dtype=dtype,
                      ntp_loss_weight=args.ntp_loss_weight, flow_loss_weight=args.flow_loss_weight,
                      flow_mode=args.flow_mode)
    if args.model_arch == "native_audio_dlm":
        from enhance_dream.native_audio_dlm import NativeAudioDLM
        return NativeAudioDLM(
            **common, hidden_size=args.native_hidden_size, num_layers=args.native_num_layers,
            num_attention_heads=args.native_num_attention_heads,
            num_key_value_heads=args.native_num_key_value_heads,
            intermediate_size=args.native_intermediate_size, rope_theta=args.native_rope_theta,
            attention_dropout=args.native_attention_dropout,
        )
    from enhance_dream.dream_audio_adapter import DreamAudioEnhancer
    return DreamAudioEnhancer(dream_path=args.dream_path, device_map=device_map, **common)


def assert_parameter_budget(args: argparse.Namespace, trainable_count: int) -> None:
    if args.target_trainable_params <= 0:
        return
    error = abs(trainable_count - args.target_trainable_params) / args.target_trainable_params
    if error > args.target_param_tolerance:
        raise RuntimeError(
            f"trainable parameter budget mismatch: actual={trainable_count:,}, "
            f"target={args.target_trainable_params:,}, error={error:.3%}, "
            f"tolerance={args.target_param_tolerance:.3%}"
        )


def _count_audio_files_by_path(paths: list[str] | tuple[str, ...] | None, scan_audio_files) -> list[dict[str, Any]]:
    summary = []
    for path_like in paths or []:
        path = Path(path_like)
        files = scan_audio_files(path)
        summary.append(
            {
                "path": str(path),
                "exists": path.exists(),
                "audio_files": len(files),
                "sample_files": [str(item) for item in files[:5]],
            }
        )
    return summary


def build_run_metadata(
    args: argparse.Namespace,
    output_dir: Path,
    run_name: str,
    sample_size: int,
    dataloader,
    degrader,
    model: torch.nn.Module,
    total_params: int,
    trainable_count: int,
    accelerator: Accelerator,
    scan_audio_files,
) -> dict[str, Any]:
    trainable_ratio = trainable_count / total_params if total_params else 0.0
    if hasattr(dataloader.dataset, "summary"):
        dataset_summary = dataloader.dataset.summary()
        if isinstance(dataset_summary, dict):
            clean_sources = dataset_summary.get("se_sources", [])
            asr_sources = dataset_summary.get("asr_sources", [])
        else:
            clean_sources = dataset_summary
            asr_sources = []
    else:
        clean_sources = _count_audio_files_by_path(args.clean_audio, scan_audio_files)
        asr_sources = []
    if getattr(degrader, "noise_pool", None) and degrader.noise_pool:
        noise_sources = degrader.noise_pool.summary()
    else:
        noise_sources = _count_audio_files_by_path(args.noise_audio, scan_audio_files)
    if getattr(degrader, "rir_pool", None) and degrader.rir_pool:
        rir_sources = degrader.rir_pool.summary()
    else:
        rir_sources = _count_audio_files_by_path(args.rir_audio, scan_audio_files)
    dataset_files = getattr(dataloader.dataset, "files", [])

    return {
        "run_name": run_name,
        "output_dir": str(output_dir),
        "config": args.config,
        "training": {
            "max_steps": args.max_steps,
            "progress_every": args.progress_every,
            "per_device_batch": args.batch_size,
            "num_processes": accelerator.num_processes,
            "grad_accum_steps": args.grad_accum_steps,
            "global_batch": args.batch_size * accelerator.num_processes * args.grad_accum_steps,
            "sample_rate": args.sample_rate,
            "codec_sample_rate": args.codec_sample_rate,
            "seconds": args.seconds,
            "variable_length": bool(getattr(args, "variable_length", False)),
            "length_bucketing": bool(getattr(args, "length_bucketing", False)),
            "length_bucket_boundaries_sec": list(getattr(args, "length_bucket_boundaries_sec", None) or []),
            "duration_index_dir": getattr(args, "duration_index_dir", None),
            "sample_size": sample_size,
            "asr_probability": args.asr_probability,
            "asr_max_seconds": args.asr_max_seconds,
            "asr_mask_ratio": args.asr_mask_ratio,
            "mixed_precision": args.mixed_precision,
            "dtype": args.dtype,
            "train_mode": args.train_mode,
            "model_arch": args.model_arch,
            "condition_mode": args.condition_mode,
            "semantic_backbone": args.semantic_backbone,
            "fusion_mode": args.fusion_mode,
            "condition_time_mode": args.condition_time_mode,
            "condition_rate_hz": args.condition_rate_hz,
            "fusion_hidden_size": args.fusion_hidden_size,
            "fusion_num_layers": args.fusion_num_layers,
            "fusion_num_heads": args.fusion_num_heads,
            "fusion_ffn_size": args.fusion_ffn_size,
            "degradation_pipeline": getattr(args, "degradation_pipeline", "v1"),
            "degradation_config": getattr(args, "degradation_config", None),
            "degradation_seed": getattr(args, "degradation_seed", None),
        },
        "models": {
            "qwen_path": getattr(args, "qwen_path", None),
            "mot_config": ({**vars(model.model.config), "flow_representation": "bigvgan_log_mel_24k_100band_hop256",
                            "s3_io": "new_4096_code_embeddings_plus_bos", "time_direction": "source_to_clean",
                            "acoustic_decoder": "jointly_trained_qwen3_flow",
                            "noisy_mel_condition": args.flow_mode == "gaussian",
                            "source_distribution": "degraded_mel" if args.flow_mode == "noisy_bridge" else "standard_gaussian"}
                           if args.model_arch == "mot_gse" else None),
            "dream_path": args.dream_path,
            "wavlm_path": args.wavlm_path,
            "wavlm_layer_weighting": args.wavlm_layer_weighting,
            "wavlm_layer_weighting_init": args.wavlm_layer_weighting_init,
            "whisper_path": args.whisper_path,
            "whisper_sample_rate": args.whisper_sample_rate,
            "whisper_layer_weighting": args.whisper_layer_weighting,
            "whisper_layer_weighting_init": args.whisper_layer_weighting_init,
            "audio_backend": getattr(args, "audio_backend", "wavtokenizer"),
            "audio_token_rate": getattr(args, "audio_token_rate", None),
            "audio_codebook_size": args.audio_codebook_size,
            "tokenizer_type": getattr(args, "tokenizer_type", None),
            "decoder_type": getattr(args, "decoder_type", None),
            "wavtokenizer_config": args.wavtokenizer_config,
            "wavtokenizer_ckpt": args.wavtokenizer_ckpt,
            "s3tokenizer_model_name": getattr(args, "s3tokenizer_model_name", None),
            "sense_fm_ckpt": getattr(args, "sense_fm_ckpt", None),
            "native_config": {
                "hidden_size": args.native_hidden_size, "num_layers": args.native_num_layers,
                "num_attention_heads": args.native_num_attention_heads,
                "num_key_value_heads": args.native_num_key_value_heads,
                "intermediate_size": args.native_intermediate_size,
            } if args.model_arch == "native_audio_dlm" else None,
        },
        "parameters": {
            "total": total_params,
            "trainable": trainable_count,
            "frozen": total_params - trainable_count,
            "trainable_ratio": trainable_ratio,
            "by_top_module": count_parameters_by_top_module(model),
        },
        "datasets": {
            "clean_sources": clean_sources,
            "asr_sources": asr_sources,
            "noise_sources": noise_sources,
            "rir_sources": rir_sources,
            "dataset_items": len(dataloader.dataset),
            "clean_dataset_audio_files": len(dataset_files),
            "noise_files_loaded": len(getattr(degrader, "noise_files", [])),
            "rir_files_loaded": len(getattr(degrader, "rir_files", [])),
            "skipped_rir_files": len(getattr(degrader, "skipped_rir_files", [])),
            "sample_skipped_rir_files": [str(item) for item in getattr(degrader, "skipped_rir_files", [])[:10]],
            "sample_clean_files": [str(item) for item in list(dataset_files)[:10]],
        },
        "logging": {
            "report_to": args.report_to,
            "wandb_project": args.wandb_project,
            "wandb_mode": args.wandb_mode,
            "wandb_tags": args.wandb_tags,
        },
    }



def unwrap_for_custom_methods(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model

def make_wave_batch(batch_audio: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Convert [B, C, T] dataloader audio to [B, T] mono codec input."""
    if batch_audio.dim() == 3:
        batch_audio = batch_audio.mean(dim=1)
    elif batch_audio.dim() != 2:
        raise ValueError(f"Expected audio shaped [B, C, T] or [B, T], got {tuple(batch_audio.shape)}")
    batch_audio = batch_audio.to(device=device, dtype=torch.float32, non_blocking=True)
    return torch.nan_to_num(batch_audio, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)


def compute_loss_and_metrics(
    batch: dict[str, Any],
    codec,
    model: DreamAudioEnhancer,
    device: torch.device,
    source_sample_rate: int,
    mask_ratio_min: float,
    mask_ratio_max: float,
    mask_full_prob: float,
    mask_schedule: str,
    mask_pattern: str,
    span_mask_min: int,
    span_mask_max: int,
    asr_mask_ratio: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    from enhance_dream.diffusion_mask import sample_mask_ratio

    unwrapped = model
    while hasattr(unwrapped, "module"):
        unwrapped = unwrapped.module
    unwrapped = getattr(unwrapped, "_orig_mod", unwrapped)
    is_mot = getattr(unwrapped, "is_mot_gse", False)

    if is_mot:
        mask_ratio = 0.0  # All valid S3 next tokens are supervised.
    elif random.random() < mask_full_prob:
        mask_ratio = 1.0
    else:
        mask_ratio = sample_mask_ratio(
            min_ratio=mask_ratio_min,
            max_ratio=mask_ratio_max,
            schedule=mask_schedule,
        )

    tasks = [str(task).lower() for task in batch.get("task", ["se"] * len(batch["clean"]))]
    if len(tasks) != len(batch["clean"]) or any(task not in {"se", "asr"} for task in tasks):
        raise ValueError(f"Invalid batch task labels: {tasks}")
    task_indices = {
        task: [index for index, value in enumerate(tasks) if value == task]
        for task in ("se", "asr")
    }

    def select_tensor(value: torch.Tensor, indices: list[int]) -> torch.Tensor:
        index = torch.tensor(indices, dtype=torch.long, device=value.device)
        return value.index_select(0, index)

    def select_list(key: str, indices: list[int], default: str = "") -> list[str]:
        values = batch.get(key) or [default] * len(tasks)
        return [str(values[index]) for index in indices]

    source_lengths = batch.get("valid_lengths")
    se_batch = None
    code_lengths = None
    if task_indices["se"]:
        indices = task_indices["se"]
        clean_source_audio = make_wave_batch(select_tensor(batch["clean"], indices), codec.device)
        degraded_source_audio = make_wave_batch(select_tensor(batch["degraded"], indices), device)
        se_valid_lengths = (
            None
            if source_lengths is None
            else select_tensor(source_lengths, indices).to(device=codec.device, dtype=torch.long)
        )
        codec_valid_lengths = se_valid_lengths
        if source_sample_rate != codec.sample_rate:
            clean_codec_audio = AF.resample(
                clean_source_audio, source_sample_rate, codec.sample_rate
            )
            if se_valid_lengths is not None:
                codec_valid_lengths = torch.clamp(
                    (
                        se_valid_lengths.float()
                        * float(codec.sample_rate)
                        / float(source_sample_rate)
                    ).round().long(),
                    min=1,
                    max=clean_codec_audio.shape[-1],
                )
        else:
            clean_codec_audio = clean_source_audio
        with torch.no_grad():
            if codec_valid_lengths is None:
                clean_codes = codec.encode_wav(clean_codec_audio)
            else:
                clean_codes, code_lengths = codec.encode_wav_with_lengths(
                    clean_codec_audio,
                    sample_rate=codec.sample_rate,
                    valid_lengths=codec_valid_lengths,
                )
        se_batch = {
            "source_audio": degraded_source_audio.to(device),
            "clean_codes": clean_codes.to(device),
            "source_sample_rate": source_sample_rate,
            "prompts": select_list("prompt", indices),
            "mask_ratio": mask_ratio,
            "mask_pattern": mask_pattern,
            "span_mask_min": span_mask_min,
            "span_mask_max": span_mask_max,
            "code_lengths": None if code_lengths is None else code_lengths.to(device),
            "valid_lengths": (
                None if se_valid_lengths is None else se_valid_lengths.to(device)
            ),
        }
        if is_mot:
            se_batch["clean_audio"] = clean_source_audio.to(device)

    asr_batch = None
    if task_indices["asr"]:
        indices = task_indices["asr"]
        asr_valid_lengths = (
            None
            if source_lengths is None
            else select_tensor(source_lengths, indices).to(device=device, dtype=torch.long)
        )
        asr_batch = {
            "source_audio": make_wave_batch(
                select_tensor(batch["degraded"], indices), device
            ),
            "transcripts": select_list("transcript", indices),
            "source_sample_rate": source_sample_rate,
            "prompts": select_list("prompt", indices),
            "mask_ratio": float(asr_mask_ratio),
            "valid_lengths": asr_valid_lengths,
        }

    # Keep the whole trainable graph inside DDP.forward(). Calling custom methods
    # on model.module before the wrapped forward uses trainable parameters outside
    # DDP's reducer bookkeeping and can crash NCCL during sync.
    if se_batch is not None and asr_batch is not None:
        loss, diagnostics = model(task="mixed", se_batch=se_batch, asr_batch=asr_batch)
    elif asr_batch is not None:
        loss, diagnostics = model(
            task="asr",
            source_audio=asr_batch["source_audio"],
            transcripts=asr_batch["transcripts"],
            source_sample_rate=source_sample_rate,
            prompts=asr_batch["prompts"],
            asr_mask_ratio=float(asr_mask_ratio),
            valid_lengths=asr_batch["valid_lengths"],
        )
    elif se_batch is not None:
        loss, diagnostics = model(**se_batch)
    else:
        raise ValueError("Training batch contains neither SE nor ASR samples")

    asr_fraction = len(task_indices["asr"]) / max(1, len(tasks))
    metrics = {
        "token_acc": float(diagnostics["token_acc"]),
        "top5_acc": float(diagnostics["top5_acc"]),
        "prediction_mode_fraction": float(diagnostics.get("prediction_mode_fraction", 0.0)),
        "mask_ratio": float(mask_ratio * (1.0 - asr_fraction) + asr_mask_ratio * asr_fraction),
        "masked_tokens": float(diagnostics["masked_tokens"]),
        "nonfinite_logits": float(diagnostics["nonfinite_logits"]),
        "prediction_entropy": float(diagnostics.get("prediction_entropy", float("nan"))),
        "sequence_length": float(diagnostics.get("sequence_length", float("nan"))),
        "task/asr_frac": float(asr_fraction),
        "task/se_frac": float(1.0 - asr_fraction),
    }
    for key in ("ntp_loss", "flow_loss", "flow_frames", "ntp_tokens"):
        if key in diagnostics:
            metrics[key] = float(diagnostics[key])
    for key, value in diagnostics.items():
        if key.startswith("flow/"):
            metrics[key] = float(value)
    for source_key, metric_key in (
        ("se_loss", "ce_se"),
        ("asr_loss", "ce_asr"),
        ("se_token_acc", "se/token_acc"),
        ("asr_token_acc", "asr/token_acc"),
        ("se_top5_acc", "se/top5_acc"),
        ("asr_top5_acc", "asr/top5_acc"),
    ):
        if source_key in diagnostics:
            metrics[metric_key] = float(diagnostics[source_key])
    if diagnostics.get("task") == "asr":
        metrics["ce_asr"] = float(loss.detach().float().cpu())
        metrics["asr/token_acc"] = float(diagnostics["token_acc"])
        metrics["asr/top5_acc"] = float(diagnostics["top5_acc"])

    if source_lengths is not None:
        metrics["valid_wav_seconds_mean"] = (
            float(source_lengths.float().mean().cpu()) / float(max(1, source_sample_rate))
        )
        metrics["valid_wav_seconds_max"] = (
            float(source_lengths.float().max().cpu()) / float(max(1, source_sample_rate))
        )
    if code_lengths is not None:
        metrics["code_length_mean"] = float(code_lengths.float().mean().cpu())
        metrics["code_length_max"] = float(code_lengths.float().max().cpu())
    sample_losses = [float(value) for value in diagnostics.get("per_sample_loss", [])]
    if sample_losses:
        ordered_indices = task_indices["se"] + task_indices["asr"]
        se_losses = sample_losses[: len(task_indices["se"])]
        if se_losses:
            metrics["ce_full_mask" if mask_ratio >= 1.0 else "ce_partial_mask"] = (
                sum(se_losses) / len(se_losses)
            )
            metrics.setdefault("ce_se", sum(se_losses) / len(se_losses))
        asr_losses = sample_losses[len(task_indices["se"]) :]
        if asr_losses:
            metrics.setdefault("ce_asr", sum(asr_losses) / len(asr_losses))
        infos = batch.get("degrade_info") or []
        ordered_infos = [infos[index] for index in ordered_indices] if infos else []
        if len(ordered_infos) == len(sample_losses):
            clean_like = [value for value, info in zip(sample_losses, ordered_infos) if not info.get("applied")]
            degraded = [value for value, info in zip(sample_losses, ordered_infos) if info.get("applied")]
            if clean_like:
                metrics["ce_clean_like"] = sum(clean_like) / len(clean_like)
            if degraded:
                metrics["ce_degraded"] = sum(degraded) / len(degraded)
            for effect in ("codec", "packet_loss", "microphone"):
                selected = [
                    value for value, info in zip(sample_losses, ordered_infos)
                    if effect in info.get("applied", [])
                ]
                if selected:
                    metrics[f"ce_{effect}"] = sum(selected) / len(selected)
    return loss, metrics


def degradation_batch_metrics(batch: dict[str, Any]) -> dict[str, float]:
    infos = batch.get("degrade_info") or []
    if not infos:
        return {}
    total = max(1, len(infos))
    effects = (
        "noise",
        "reverb",
        "microphone",
        "clip",
        "lowpass",
        "downsample",
        "dynamic_eq",
        "codec",
        "packet_loss",
    )
    metrics = {f"degrade/{name}_frac": 0.0 for name in effects}
    snrs = []
    clip_bounds = []
    packet_loss_rates = []
    effect_counts = []
    bypass_count = 0
    v2_count = 0
    scenario_counts: dict[str, int] = {}
    for info in infos:
        if info.get("bypassed"):
            bypass_count += 1
        applied = set(info.get("applied", []))
        effect_counts.append(len(applied))
        for name in effects:
            if name in applied:
                metrics[f"degrade/{name}_frac"] += 1.0 / total
        if "snr_db" in info:
            snrs.append(float(info["snr_db"]))
        if "clip_bound" in info:
            clip_bounds.append(float(info["clip_bound"]))
        if "packet_loss_rate" in info:
            packet_loss_rates.append(float(info["packet_loss_rate"]))
        if info.get("pipeline_version") == "v2":
            v2_count += 1
            scenario = str(info.get("scenario", "unknown"))
            scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1
    metrics["degrade/effects_per_sample"] = sum(effect_counts) / total
    metrics["degrade/bypass_frac"] = bypass_count / total
    if snrs:
        metrics["degrade/snr_db_mean"] = sum(snrs) / len(snrs)
    if clip_bounds:
        metrics["degrade/clip_bound_mean"] = sum(clip_bounds) / len(clip_bounds)
    if packet_loss_rates:
        metrics["degrade/packet_loss_rate_mean"] = sum(packet_loss_rates) / len(packet_loss_rates)
    if v2_count:
        metrics["degrade/v2_frac"] = v2_count / total
        for scenario, count in scenario_counts.items():
            metrics[f"degrade/scenario_{scenario}_frac"] = count / total
    return metrics


def learning_rate_for_step(args: argparse.Namespace, step: int) -> float:
    schedule_step = max(0, step - args.lr_schedule_start_step)
    schedule_steps = max(1, args.max_steps - args.lr_schedule_start_step)
    if args.warmup_steps > 0 and schedule_step < args.warmup_steps:
        return args.lr * float(schedule_step + 1) / float(args.warmup_steps)
    if args.lr_schedule == "constant":
        return args.lr
    progress_denom = max(1, schedule_steps - max(0, args.warmup_steps))
    progress = min(1.0, max(0.0, (schedule_step - args.warmup_steps) / progress_denom))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine)


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


CE_BREAKDOWN_KEYS = (
    "ce_full_mask",
    "ce_partial_mask",
    "ce_clean_like",
    "ce_degraded",
    "ce_codec",
    "ce_packet_loss",
    "ce_microphone",
)


@torch.no_grad()
def run_validation(
    accelerator: Accelerator,
    dataloader,
    codec,
    model: DreamAudioEnhancer,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, float]:
    if dataloader is None:
        return {}
    model.eval()
    losses = []
    accs = []
    top5_accs = []
    prediction_mode_fractions = []
    entropies = []
    masks = []
    ce_metric_values: dict[str, list[torch.Tensor]] = {}
    ratio_buckets: dict[float, dict[str, list[torch.Tensor]]] = {}
    valid_ratios = args.valid_mask_ratios or [args.valid_mask_ratio]
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= args.valid_batches:
            break
        valid_ratio = float(valid_ratios[batch_idx % len(valid_ratios)])
        loss, metrics = compute_loss_and_metrics(
            batch=batch,
            codec=codec,
            model=model,
            device=device,
            source_sample_rate=args.sample_rate,
            mask_ratio_min=valid_ratio,
            mask_ratio_max=valid_ratio,
            mask_full_prob=0.0,
            mask_schedule="uniform",
            mask_pattern=args.mask_pattern,
            span_mask_min=args.span_mask_min,
            span_mask_max=args.span_mask_max,
        )
        losses.append(accelerator.gather(loss.detach()).mean())
        accs.append(torch.tensor(metrics["token_acc"], device=device))
        top5_accs.append(torch.tensor(metrics["top5_acc"], device=device))
        prediction_mode_fractions.append(torch.tensor(metrics["prediction_mode_fraction"], device=device))
        if math.isfinite(metrics.get("prediction_entropy", float("nan"))):
            entropies.append(torch.tensor(metrics["prediction_entropy"], device=device))
        masks.append(torch.tensor(metrics["mask_ratio"], device=device))
        # Every rank executes the same collectives even when an optional
        # degradation is absent from its local validation batch.
        for key in CE_BREAKDOWN_KEYS:
            present = key in metrics
            value_and_count = torch.tensor(
                [metrics.get(key, 0.0), float(present)],
                device=device,
            )
            gathered = accelerator.gather(value_and_count).reshape(-1, 2)
            count = gathered[:, 1].sum()
            if count.item() > 0:
                ce_metric_values.setdefault(key, []).append(gathered[:, 0].sum() / count)
        bucket = ratio_buckets.setdefault(valid_ratio, {"loss": [], "acc": [], "top5": [], "mode": []})
        bucket["loss"].append(losses[-1])
        bucket["acc"].append(accs[-1])
        bucket["top5"].append(top5_accs[-1])
        bucket["mode"].append(prediction_mode_fractions[-1])
    model.train()
    if not losses:
        return {}
    result = {
        "valid/loss": float(torch.stack(losses).mean().cpu()),
        "valid/token_acc": float(accelerator.gather(torch.stack(accs)).mean().cpu()),
        "valid/top5_acc": float(accelerator.gather(torch.stack(top5_accs)).mean().cpu()),
        "valid/prediction_mode_fraction": float(
            accelerator.gather(torch.stack(prediction_mode_fractions)).mean().cpu()
        ),
        "valid/mask_ratio": float(accelerator.gather(torch.stack(masks)).mean().cpu()),
    }
    if entropies:
        result["valid/prediction_entropy"] = float(accelerator.gather(torch.stack(entropies)).mean().cpu())
    for key, values in ce_metric_values.items():
        result[f"valid/{key}"] = float(torch.stack(values).mean().cpu())
    for ratio, bucket in ratio_buckets.items():
        prefix = f"valid/mask_{ratio:.2f}"
        result[f"{prefix}/loss"] = float(torch.stack(bucket["loss"]).mean().cpu())
        result[f"{prefix}/token_acc"] = float(accelerator.gather(torch.stack(bucket["acc"])).mean().cpu())
        result[f"{prefix}/top5_acc"] = float(accelerator.gather(torch.stack(bucket["top5"])).mean().cpu())
        result[f"{prefix}/prediction_mode_fraction"] = float(accelerator.gather(torch.stack(bucket["mode"])).mean().cpu())
    return result


def trainable_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def load_trainable_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    unexpected = []
    params = dict(model.named_parameters())
    for name, value in state.items():
        if name not in params:
            unexpected.append(name)
            continue
        if tuple(params[name].shape) != tuple(value.shape):
            raise ValueError(
                f"Checkpoint shape mismatch for {name}: model={tuple(params[name].shape)} "
                f"checkpoint={tuple(value.shape)}"
            )
        params[name].data.copy_(value.to(params[name].device, dtype=params[name].dtype))

    missing = sorted(
        name for name, param in params.items()
        if param.requires_grad and name not in state
    )
    if missing:
        sample = ", ".join(missing[:10])
        raise ValueError(f"Checkpoint is missing {len(missing)} trainable tensors: {sample}")
    if unexpected:
        print(f"warning: skipped {len(unexpected)} checkpoint tensors that are not in the current model")


def load_resume_checkpoint(resume_path: str | Path) -> tuple[dict[str, Any], Path]:
    path = Path(resume_path).expanduser()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "model_trainable" not in checkpoint and "path" in checkpoint:
        pointed = Path(str(checkpoint["path"])).expanduser()
        candidates: list[Path] = []
        if pointed.is_absolute():
            candidates.append(pointed)
        else:
            # latest.pt may store a path relative to the run dir, CWD, or only a basename.
            candidates.extend(
                [
                    path.parent / pointed,
                    Path.cwd() / pointed,
                    path.parent / pointed.name,
                ]
            )
        pointed_path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if pointed_path is None:
            raise FileNotFoundError(
                f"Pointer checkpoint {path} references {checkpoint['path']!r}, "
                f"but none of these exist: {[str(c) for c in candidates]}"
            )
        checkpoint = torch.load(pointed_path, map_location="cpu", weights_only=False)
        return checkpoint, pointed_path
    return checkpoint, path


def save_checkpoint(
    output_dir: Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    accelerator: Accelerator,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"checkpoint_step_{step:08d}.pt"
    tmp_path = ckpt_path.with_suffix(".tmp")
    unwrapped_model = accelerator.unwrap_model(model)
    from enhance_dream.audio_backend import audio_backend_identity

    ckpt_args = vars(args).copy()
    ckpt_args.update(audio_backend_identity(args))
    accelerator.save(
        {
            "step": step,
            "model_trainable": trainable_state_dict(unwrapped_model),
            "optimizer": optimizer.state_dict(),
            "args": ckpt_args,
            "audio_backend": audio_backend_identity(args),
            "rng_state": {
                "python": random.getstate(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        },
        tmp_path,
    )
    os.replace(tmp_path, ckpt_path)
    latest_path = output_dir / "latest.pt"
    accelerator.save({"path": str(ckpt_path), "step": step}, latest_path)
    return ckpt_path


def write_run_config(output_dir: Path, args: argparse.Namespace) -> None:
    from enhance_dream.audio_backend import audio_backend_identity

    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    payload = vars(args).copy()
    payload.update(audio_backend_identity(args))
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def write_run_metadata(output_dir: Path, metadata: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "run_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)


class StageTimer:
    def __init__(self, accelerator: Accelerator) -> None:
        self.accelerator = accelerator
        self.start_time = time.time()
        self.last_time = self.start_time

    def log(self, message: str) -> None:
        now = time.time()
        self.accelerator.print(
            f"[startup +{now - self.start_time:7.1f}s | +{now - self.last_time:6.1f}s] {message}"
        )
        self.last_time = now


def tracker_config(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    config = vars(args).copy()
    config["resolved_output_dir"] = str(output_dir)
    return config


def init_trackers(accelerator: Accelerator, args: argparse.Namespace, output_dir: Path) -> None:
    if args.report_to == "none":
        return

    init_kwargs: dict[str, dict[str, Any]] = {}
    if args.report_to in ("wandb", "all"):
        wandb_kwargs: dict[str, Any] = {
            "name": args.run_name,
            "dir": str(output_dir),
            "mode": args.wandb_mode,
        }
        if args.wandb_entity:
            wandb_kwargs["entity"] = args.wandb_entity
        if args.wandb_tags:
            wandb_kwargs["tags"] = args.wandb_tags
        init_kwargs["wandb"] = wandb_kwargs

    accelerator.init_trackers(
        project_name=args.wandb_project,
        config=tracker_config(args, output_dir),
        init_kwargs=init_kwargs,
    )


@torch.no_grad()
def run_mot_flow_probe(accelerator, model, codec, batch, args, output_dir, step):
    """ODE rollout on one fixed training example, with oracle semantic tokens."""
    unwrapped = accelerator.unwrap_model(model)
    was_training = unwrapped.training
    clean = make_wave_batch(batch["clean"], codec.device)
    noisy = make_wave_batch(batch["degraded"], accelerator.device)
    lengths = batch["valid_lengths"].to(codec.device)
    clean_codec = AF.resample(clean, args.sample_rate, codec.sample_rate)
    codec_lengths = (lengths.float()*codec.sample_rate/args.sample_rate).round().long().clamp(
        min=1, max=clean_codec.shape[-1])
    codes, code_lengths = codec.encode_wav_with_lengths(
        clean_codec, sample_rate=codec.sample_rate, valid_lengths=codec_lengths)
    try:
        unwrapped.eval()
        devices = [accelerator.device.index] if accelerator.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), accelerator.autocast():
            torch.manual_seed(args.seed)
            metrics, mels = unwrapped.flow_probe(
                source_audio=noisy, clean_audio=clean, clean_codes=codes,
                source_sample_rate=args.sample_rate, valid_lengths=lengths,
                code_lengths=code_lengths, steps=args.mot_probe_steps)
        payload = {f"train_probe_oracle_s3/{key}": value for key, value in metrics.items()}
        accelerator.log(payload, step=step)
        probe_dir = output_dir / "flow_probes"
        probe_dir.mkdir(exist_ok=True)
        torch.save({"step": step, "metrics": metrics, "mels": mels,
                    "semantic_condition": "ground_truth_s3", "split": "fixed_training_example"},
                   probe_dir / f"step_{step:08d}.pt")
        with (output_dir / "flow_probe_metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **payload}) + "\n")
        if args.report_to in ("wandb", "all"):
            import wandb
            tracker = accelerator.get_tracker("wandb", unwrap=True)
            tracker.log({f"train_probe_oracle_s3/{name}_mel": wandb.Image(
                ((mel.transpose(0, 1).numpy()+12)*255/16).clip(0, 255).astype("uint8"),
                caption=f"{name}, fixed training sample, oracle S3, log-mel scale [-12,4]")
                for name, mel in mels.items()}, step=step)
        accelerator.print(f"flow probe (fixed train sample, oracle S3) step={step} "
                          f"noisy_mse={metrics['noisy_mel_mse']:.4f} "
                          f"sampled_mse={metrics['sampled_mel_mse']:.4f} "
                          f"improvement_db={metrics['mse_improvement_db']:.2f}")
    finally:
        unwrapped.train(was_training)


def main() -> None:
    args = parse_args()
    from enhance_dream.audio_backend import build_audio_backend
    from enhance_dream.dream_audio_adapter import DreamAudioEnhancer
    from online_degrade_pairs import (
        build_degrader,
        build_weighted_file_pool,
        create_mixed_task_dataloader,
        create_pair_dataloader,
    )
    from online_degrade_pairs.audio_file_dataset import scan_audio_files

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum_steps,
        mixed_precision=args.mixed_precision,
        log_with=None if args.report_to == "none" else args.report_to,
        kwargs_handlers=[
            InitProcessGroupKwargs(timeout=timedelta(minutes=args.ddp_timeout_minutes)),
        ],
    )
    stage = StageTimer(accelerator)
    actual_global_batch = args.batch_size * args.grad_accum_steps * accelerator.num_processes
    if args.expected_global_batch and actual_global_batch != args.expected_global_batch:
        raise ValueError(f"Expected global batch {args.expected_global_batch}, got {actual_global_batch}")
    stage.log(
        f"process initialized | rank={accelerator.process_index}/{accelerator.num_processes} "
        f"device={accelerator.device} ddp_timeout={args.ddp_timeout_minutes}min"
    )
    # Keep randomly initialized trainable modules identical across ranks. Some
    # systems fail DDP's construction-time parameter sync for huge replicas, so
    # model initialization must be deterministic before DDP wrapping.
    set_seed(args.seed)

    if accelerator.device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError(
            "CUDA is not available, so Accelerate selected CPU. Dream-7B training on CPU is not practical and will look hung. "
            "Fix the NVIDIA driver / PyTorch CUDA build, then rerun. If you intentionally want CPU debugging, pass --allow-cpu."
        )

    run_name = args.run_name or time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / run_name
    stage.log(f"run setup | run_name={run_name} output_dir={output_dir}")

    if accelerator.is_main_process:
        write_run_config(output_dir, args)
    accelerator.wait_for_everyone()
    init_trackers(accelerator, args, output_dir)

    device = accelerator.device
    sample_size = int(round(args.sample_rate * args.seconds))

    stage.log("building online degrader and noise/RIR asset pools")
    noise_pool = None
    rir_pool = None
    if args.noise_sources:
        noise_pool = build_weighted_file_pool(args.noise_sources, filter_rir_names=False)
        stage.log(f"noise pool | sources={noise_pool.num_sources} files={len(noise_pool):,}")
    if args.rir_sources:
        rir_pool = build_weighted_file_pool(args.rir_sources, filter_rir_names=True)
        stage.log(f"rir pool | sources={rir_pool.num_sources} files={len(rir_pool):,}")

    degrader = build_degrader(args, noise_pool=noise_pool, rir_pool=rir_pool, deterministic=False)
    stage.log(
        f"degrader ready | noise_files={len(degrader.noise_files):,} "
        f"rir_files={len(degrader.rir_files):,} "
        f"skipped_rir_files={len(getattr(degrader, 'skipped_rir_files', [])):,}"
    )
    if getattr(degrader, "unsupported_codec_profiles", None):
        stage.log(
            "V2 codec profiles disabled by local libsndfile capabilities | "
            f"profiles={sorted(degrader.unsupported_codec_profiles)}"
        )
    stage.log("building dataloader")
    common_loader_args = dict(
        sample_rate=args.sample_rate,
        sample_size=sample_size,
        batch_size=args.batch_size,
        degrader=degrader,
        audio_channels=args.audio_channels,
        random_crop=not args.no_random_crop,
        normalize=not args.no_normalize,
        length_bucketing=bool(args.length_bucketing),
        length_bucket_boundaries_sec=args.length_bucket_boundaries_sec,
        duration_index_dir=args.duration_index_dir if args.length_bucketing else None,
        num_workers=args.num_workers,
        pin_memory=(not args.no_pin_memory) and device.type == "cuda",
        drop_last=not args.keep_last_batch,
        prompt_library=None if args.no_text_prompt else args.prompt_library,
        prompt_dropout=args.prompt_dropout,
        prompt_generic_prob=args.prompt_generic_prob,
        prompt_alt_prob=args.prompt_alt_prob,
        prompt_professional_prob=args.prompt_professional_prob,
        prompt_scene_prob=args.prompt_scene_prob,
    )
    if args.asr_probability > 0:
        dataloader = create_mixed_task_dataloader(
            clean_sources=args.clean_sources,
            asr_sources=args.asr_sources,
            samples_per_epoch=args.samples_per_epoch,
            asr_probability=args.asr_probability,
            asr_max_seconds=args.asr_max_seconds,
            asr_min_seconds=args.asr_min_seconds,
            asr_bucket_boundaries_sec=args.asr_length_bucket_boundaries_sec,
            asr_written_probability=args.asr_written_probability,
            asr_prompt_library=args.asr_prompt_library,
            asr_language_prompt_probability=args.asr_language_prompt_probability,
            **common_loader_args,
        )
    else:
        dataloader = create_pair_dataloader(
            audio_paths=None if args.clean_sources else args.clean_audio,
            clean_sources=args.clean_sources,
            samples_per_epoch=args.samples_per_epoch,
            variable_length=bool(args.variable_length),
            shuffle=True,
            **common_loader_args,
        )
    if len(dataloader) == 0:
        raise RuntimeError("Dataloader is empty. Check clean data config, --batch-size, and --keep-last-batch.")
    dataset_summary = dataloader.dataset.summary() if hasattr(dataloader.dataset, "summary") else None
    source_rows = (
        dataset_summary.get("se_sources", [])
        if isinstance(dataset_summary, dict)
        else dataset_summary or []
    )
    for row in source_rows:
        stage.log(
            f"clean source | {row['name']} type={row['type']} items={row['num_items']:,} "
            f"weight={row['weight']:.4f} hours={row.get('duration_hours')}"
        )
        if row.get("bucket_counts") is not None:
            stage.log(f"clean source buckets | {row['name']} counts={row['bucket_counts']}")
    if isinstance(dataset_summary, dict):
        for row in dataset_summary.get("asr_sources", []):
            stage.log(
                f"asr source | {row['name']} items={row['num_items']:,} "
                f"weight={row['weight']:.4f} mode={row['degradation_mode']} "
                f"language={row.get('language')}"
            )
    if bool(args.length_bucketing) and hasattr(dataloader.dataset, "bucket_boundaries_sec"):
        stage.log(
            f"length bucketing | boundaries_sec={dataloader.dataset.bucket_boundaries_sec} "
            f"bucket_weights={dataloader.dataset.bucket_weights}"
        )
    stage.log(f"dataloader ready | dataset_items={len(dataloader.dataset):,} batches_per_epoch={len(dataloader):,}")

    valid_dataloader = None
    if args.valid_clean_audio and args.valid_every > 0:
        stage.log("building validation dataloader")
        valid_degrader = build_degrader(args, noise_pool=noise_pool, rir_pool=rir_pool, deterministic=True)
        valid_dataloader = create_pair_dataloader(
            audio_paths=args.valid_clean_audio,
            sample_rate=args.sample_rate,
            sample_size=sample_size,
            batch_size=args.valid_batch_size or args.batch_size,
            degrader=valid_degrader,
            audio_channels=args.audio_channels,
            random_crop=False,
            normalize=not args.no_normalize,
            variable_length=bool(args.variable_length),
            shuffle=False,
            num_workers=args.valid_num_workers,
            pin_memory=(not args.no_pin_memory) and device.type == "cuda",
            drop_last=False,
            prompt_library=None if args.no_text_prompt else args.prompt_library,
            prompt_dropout=0.0,
            prompt_generic_prob=args.prompt_generic_prob,
            prompt_alt_prob=args.prompt_alt_prob,
            prompt_professional_prob=args.prompt_professional_prob,
            prompt_scene_prob=args.prompt_scene_prob,
        )
        stage.log(f"validation dataloader ready | dataset_items={len(valid_dataloader.dataset):,} batches={len(valid_dataloader):,}")

    from enhance_dream.audio_backend import assert_compatible_audio_backend, audio_backend_identity

    backend_name = str(getattr(args, "audio_backend", "wavtokenizer") or "wavtokenizer").strip().lower()
    # Training only needs target encode_wav; never pull CFM/BigVGAN into the train process.
    if backend_name == "s3_sense":
        args.sense_load_decoder = False
    stage.log(
        f"loading audio backend | backend={backend_name} "
        f"token_rate={getattr(args, 'audio_token_rate', None)} "
        f"wavtokenizer=({args.wavtokenizer_config}, {args.wavtokenizer_ckpt}) "
        f"s3=({getattr(args, 's3tokenizer_model_name', None)}, {getattr(args, 's3tokenizer_download_root', None)})"
    )
    # Keep a device hint for factory backends that need it at construction time.
    args.device = str(device)
    audio_backend = build_audio_backend(args)
    codec = audio_backend.tokenizer
    identity = audio_backend_identity(args, backend=audio_backend)
    for key, value in identity.items():
        setattr(args, key, value)
    if accelerator.is_main_process:
        write_run_config(output_dir, args)
    stage.log(f"audio backend ready | {audio_backend.metadata()}")

    semantic_path = args.whisper_path if args.semantic_backbone == "whisper" else args.wavlm_path
    backbone_path = args.qwen_path if args.model_arch == "mot_gse" else args.dream_path
    stage.log(
        f"loading enhancement model | arch={args.model_arch} weights={backbone_path} "
        f"condition={args.semantic_backbone} condition_weights={semantic_path}"
    )
    set_seed(args.seed)
    model = build_enhancer(args).to(device)
    stage.log("enhancement model loaded and moved to device")

    if args.gradient_checkpointing and hasattr(model.model, "gradient_checkpointing_enable"):
        model.model.gradient_checkpointing_enable()
        stage.log("gradient checkpointing enabled")

    freeze_for_train_mode(model, args.train_mode, args)
    if args.trainable_param_dtype == "float32":
        cast_trainable_parameters(model, torch.float32)
    stage.log(
        f"train mode applied | train_mode={args.train_mode} "
        f"trainable_dtypes={trainable_dtype_summary(model)}"
    )
    if args.compile:
        stage.log("torch.compile start")
        model = torch.compile(model)
        stage.log("torch.compile done")

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters. Check --train-mode and model setup.")

    optimizer = AdamW(
        trainable_params,
        lr=args.lr,
        betas=tuple(args.betas),
        weight_decay=args.weight_decay,
        foreach=args.optimizer_foreach,
    )
    stage.log(f"optimizer ready | foreach={args.optimizer_foreach}")

    start_step = 0
    if args.resume:
        checkpoint, resume_path = load_resume_checkpoint(args.resume)
        if args.model_arch == "mot_gse" and checkpoint.get("args", {}).get("model_arch") != "mot_gse":
            raise ValueError("MoT GSE must resume from a MoT GSE checkpoint")
        if args.model_arch == "mot_gse" and checkpoint.get("args", {}).get("flow_mode", "gaussian") != args.flow_mode:
            raise ValueError("Cannot resume a checkpoint with a different flow source/conditioning mode")
        ckpt_identity = checkpoint.get("audio_backend") or checkpoint.get("args")
        assert_compatible_audio_backend(ckpt_identity, args, context=f"resume from {resume_path}")
        load_trainable_state(model, checkpoint["model_trainable"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        rng_state = checkpoint.get("rng_state")
        if rng_state:
            random.setstate(rng_state["python"])
            torch.set_rng_state(rng_state["torch"])
            if torch.cuda.is_available() and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
        accelerator.print(f"resumed from {resume_path} at step {start_step}")
        del checkpoint
    set_optimizer_lr(optimizer, learning_rate_for_step(args, start_step))

    total_params, trainable_count = count_parameters(model)
    assert_parameter_budget(args, trainable_count)
    stage.log(f"parameter count ready | trainable={trainable_count:,} total={total_params:,}")
    if accelerator.is_main_process:
        stage.log("building run metadata")
        run_metadata = build_run_metadata(
            args=args,
            output_dir=output_dir,
            run_name=run_name,
            sample_size=sample_size,
            dataloader=dataloader,
            degrader=degrader,
            model=model,
            total_params=total_params,
            trainable_count=trainable_count,
            accelerator=accelerator,
            scan_audio_files=scan_audio_files,
        )
    else:
        run_metadata = {
            "datasets": {
                "clean_sources": [],
                "asr_sources": [],
                "noise_sources": [],
                "rir_sources": [],
                "rir_files_loaded": len(getattr(degrader, "rir_files", [])),
                "skipped_rir_files": len(getattr(degrader, "skipped_rir_files", [])),
            },
            "parameters": {
                "trainable_ratio": trainable_count / total_params if total_params else 0.0,
            },
        }
    if accelerator.is_main_process:
        write_run_metadata(output_dir, run_metadata)
        with (output_dir / "parameter_summary.json").open("w", encoding="utf-8") as f:
            json.dump(run_metadata.get("parameters", {}), f, indent=2, sort_keys=True)
        stage.log("run metadata saved")
    if args.debug_parameters:
        param_tensors = sum(1 for _ in model.parameters())
        param_count = sum(p.numel() for p in model.parameters())
        trainable_count_debug = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[BEFORE PREPARE] rank={accelerator.process_index} "
            f"local_rank={accelerator.local_process_index} "
            f"device={accelerator.device} "
            f"model={type(model)} "
            f"param_tensors={param_tensors} "
            f"params={param_count} "
            f"trainable={trainable_count_debug}",
            flush=True,
        )
        for name, p in list(model.named_parameters())[:10]:
            print(
                f"[BEFORE PREPARE] rank={accelerator.process_index} "
                f"{name} {tuple(p.shape)} requires_grad={p.requires_grad}",
                flush=True,
            )

    stage.log("accelerator.prepare start | DDP parameter verification may take a while on 8 GPUs")
    if valid_dataloader is not None:
        model, optimizer, dataloader, valid_dataloader = accelerator.prepare(model, optimizer, dataloader, valid_dataloader)
    else:
        model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    stage.log("accelerator.prepare done")
    set_seed(args.seed + accelerator.process_index)
    trainable_params = [param for param in model.parameters() if param.requires_grad]

    startup_metrics = {
        "run/dataset_items": len(dataloader.dataset),
        "run/noise_files": len(degrader.noise_files),
        "run/rir_files": len(degrader.rir_files),
        "run/skipped_rir_files": len(getattr(degrader, "skipped_rir_files", [])),
        "run/per_device_batch": args.batch_size,
        "run/global_batch": args.batch_size * accelerator.num_processes * args.grad_accum_steps,
        "run/sample_size": sample_size,
        "run/asr_probability": args.asr_probability,
        "run/num_processes": accelerator.num_processes,
        "run/grad_accum_steps": args.grad_accum_steps,
        "run/trainable_parameters": trainable_count,
        "run/total_parameters": total_params,
        "run/max_optimizer_steps": args.max_steps,
        "run/sample_budget": actual_global_batch * args.max_steps,
    }
    accelerator.log(startup_metrics, step=start_step)

    accelerator.print(
        f"training start | run_name={run_name} | distributed={accelerator.num_processes} processes | device={device} | "
        f"output_dir={output_dir} | "
        f"dataset_items={len(dataloader.dataset)} | per_device_batch={args.batch_size} | "
        f"noise_files={len(degrader.noise_files)} | rir_files={len(degrader.rir_files)} | "
        f"skipped_rir_files={len(getattr(degrader, 'skipped_rir_files', []))} | "
        f"global_batch={args.batch_size * accelerator.num_processes * args.grad_accum_steps} | "
        f"sample_size={sample_size} | variable_length={bool(args.variable_length)} | "
        f"length_bucketing={bool(args.length_bucketing)} | "
        f"asr_probability={args.asr_probability:.3f} | asr_max_seconds={args.asr_max_seconds:g} | "
        f"seconds={args.seconds} | source_sr={args.sample_rate} | codec_sr={args.codec_sample_rate} | "
        f"condition={args.condition_mode}/{args.semantic_backbone}/{args.fusion_mode} | mask={args.mask_pattern} | "
        f"text_prompt={not args.no_text_prompt} | prompt_alt={args.prompt_alt_prob} | "
        f"prompt_professional={args.prompt_professional_prob} | prompt_scene={args.prompt_scene_prob} | "
        f"trainable={trainable_count:,}/{total_params:,}"
    )
    def _source_file_count(item: dict[str, Any]) -> int:
        for key in ("audio_files", "num_files", "num_items"):
            if key in item and item[key] is not None:
                return int(item[key])
        return 0

    clean_source_rows = run_metadata["datasets"]["clean_sources"]
    asr_source_rows = run_metadata["datasets"].get("asr_sources", [])
    noise_source_rows = run_metadata["datasets"]["noise_sources"]
    rir_source_rows = run_metadata["datasets"]["rir_sources"]
    accelerator.print(
        "dataset sources | "
        f"clean={sum(_source_file_count(item) for item in clean_source_rows):,} items "
        f"from {len(args.clean_sources or args.clean_audio or [])} source(s) | "
        f"asr={sum(_source_file_count(item) for item in asr_source_rows):,} items "
        f"from {len(args.asr_sources or [])} source(s) | "
        f"noise={sum(_source_file_count(item) for item in noise_source_rows):,} files "
        f"from {len(args.noise_sources or args.noise_audio or []):,} source(s) | "
        f"rir_scanned={sum(_source_file_count(item) for item in rir_source_rows):,} files "
        f"from {len(args.rir_sources or args.rir_audio or []):,} source(s) | "
        f"rir_loaded={run_metadata['datasets']['rir_files_loaded']:,} | "
        f"rir_skipped={run_metadata['datasets']['skipped_rir_files']:,}"
    )
    accelerator.print(
        f"parameter summary | total={total_params:,} | trainable={trainable_count:,} | "
        f"frozen={total_params - trainable_count:,} | trainable_ratio={run_metadata['parameters']['trainable_ratio']:.4%}"
    )
    accelerator.print(f"run metadata saved: {output_dir / 'run_metadata.json'}")
    stage.log("entering training loop")

    model.train()
    step = start_step
    running_loss = 0.0
    running_metric_sums: dict[str, float] = {}
    running_metric_counts: dict[str, int] = {}
    running_count = 0
    micro_step = 0
    first_batch_logged = False
    first_loss_logged = False
    mot_probe_batch = None
    last_log_time = time.time()
    optimizer.zero_grad(set_to_none=True)

    while step < args.max_steps:
        for batch in dataloader:
            if (args.model_arch == "mot_gse" and args.mot_probe_every > 0
                    and accelerator.is_main_process and mot_probe_batch is None):
                mot_probe_batch = {key: batch[key][:1].detach().cpu().clone()
                                   for key in ("clean", "degraded", "valid_lengths")}
                if not (output_dir / "flow_probe_input.pt").exists():
                    torch.save(mot_probe_batch, output_dir / "flow_probe_input.pt")
                else:
                    mot_probe_batch = torch.load(output_dir / "flow_probe_input.pt", weights_only=True)
            micro_step += 1
            if not first_batch_logged:
                accelerator.print("first batch fetched; computing first loss")
                first_batch_logged = True
            if args.progress_every > 0 and micro_step % args.progress_every == 0:
                accelerator.print(
                    f"micro_step={micro_step} optimizer_step={step} "
                    f"accum_slot={(micro_step - 1) % args.grad_accum_steps + 1}/{args.grad_accum_steps}"
                )
            with accelerator.accumulate(model):
                loss, loss_metrics = compute_loss_and_metrics(
                    batch=batch,
                    codec=codec,
                    model=model,
                    device=device,
                    source_sample_rate=args.sample_rate,
                    mask_ratio_min=args.mask_ratio_min,
                    mask_ratio_max=args.mask_ratio_max,
                    mask_full_prob=args.mask_full_prob,
                    mask_schedule=args.mask_schedule,
                    mask_pattern=args.mask_pattern,
                    span_mask_min=args.span_mask_min,
                    span_mask_max=args.span_mask_max,
                    asr_mask_ratio=args.asr_mask_ratio,
                )
                batch_metrics = {**loss_metrics, **degradation_batch_metrics(batch)}

                accelerator.backward(loss)
                local_loss = loss.detach().float()
                if not first_loss_logged:
                    accelerator.print(f"first loss computed: {float(local_loss.cpu()):.4f}")
                    first_loss_logged = True
                running_loss += float(local_loss.cpu())
                for key, value in batch_metrics.items():
                    running_metric_sums[key] = running_metric_sums.get(key, 0.0) + float(value)
                    running_metric_counts[key] = running_metric_counts.get(key, 0) + 1
                running_count += 1

                if accelerator.sync_gradients:
                    grad_norm_value = None
                    if args.max_grad_norm > 0:
                        grad_norm = accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                        if grad_norm is not None:
                            grad_norm_value = float(grad_norm.detach().float().cpu())
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    step += 1
                    set_optimizer_lr(optimizer, learning_rate_for_step(args, step))
                    if step % args.log_every == 0 or step == 1:
                        elapsed = max(1e-6, time.time() - last_log_time)
                        # Report both ranks, including metrics whose keys depend
                        # on the degradations sampled on each rank.
                        if args.model_arch == "mot_gse" and accelerator.num_processes > 1:
                            gathered = [None] * accelerator.num_processes
                            torch.distributed.all_gather_object(gathered, {
                                "loss": running_loss, "count": running_count,
                                "sums": running_metric_sums, "counts": running_metric_counts,
                                "elapsed": elapsed})
                            running_loss = sum(item["loss"] for item in gathered)
                            running_count = sum(item["count"] for item in gathered)
                            elapsed = max(item["elapsed"] for item in gathered)
                            keys = set().union(*(item["sums"] for item in gathered))
                            running_metric_sums = {k: sum(item["sums"].get(k, 0.) for item in gathered) for k in keys}
                            running_metric_counts = {k: sum(item["counts"].get(k, 0) for item in gathered) for k in keys}
                        avg_loss = running_loss / max(1, running_count)
                        rank_factor = accelerator.num_processes if args.model_arch == "mot_gse" else 1
                        steps_per_sec = running_count / (elapsed * rank_factor)
                        avg_metrics = {
                            key: value / max(1, running_metric_counts.get(key, 0))
                            for key, value in running_metric_sums.items()
                        }
                        log_payload = {
                            "train/loss": avg_loss,
                            "train/lr": optimizer.param_groups[0]["lr"],
                            "train/micro_batches_per_sec": steps_per_sec,
                            "train/token_acc": avg_metrics.get("token_acc", 0.0),
                            "train/top5_acc": avg_metrics.get("top5_acc", 0.0),
                            "train/prediction_mode_fraction": avg_metrics.get("prediction_mode_fraction", 0.0),
                            "train/mask_ratio": avg_metrics.get("mask_ratio", 0.0),
                            "train/nonfinite_logits": avg_metrics.get("nonfinite_logits", 0.0),
                            "train/task/asr_frac": avg_metrics.get("task/asr_frac", 0.0),
                        }
                        if args.model_arch == "mot_gse":
                            log_payload.update({
                                "train/global_samples_per_sec": steps_per_sec * args.batch_size * accelerator.num_processes,
                                "train/samples_seen": step * actual_global_batch,
                                "train/optimizer_steps_per_sec": steps_per_sec / args.grad_accum_steps,
                                "train/semantic_lr": optimizer.param_groups[0]["lr"],
                                "train/acoustic_lr": optimizer.param_groups[0]["lr"],
                            })
                            if device.type == "cuda":
                                log_payload["train/gpu_peak_allocated_gb_rank0"] = torch.cuda.max_memory_allocated(device) / 2**30
                        log_payload.update(wavlm_layer_weight_metrics(model))
                        for key, value in avg_metrics.items():
                            if (
                                key.startswith("degrade/")
                                or key.startswith("flow/")
                                or key in ("valid_wav_seconds_mean", "valid_wav_seconds_max", "prediction_entropy")
                                or key in ("ntp_loss", "flow_loss", "flow_frames", "ntp_tokens")
                                or key.startswith("ce_")
                                or key.startswith("asr/")
                                or key.startswith("se/")
                            ):
                                log_payload[f"train/{key}"] = value
                        if grad_norm_value is not None:
                            log_payload["train/grad_norm"] = grad_norm_value
                        accelerator.print(
                            f"step={step} loss={avg_loss:.4f} "
                            + (f"ntp={avg_metrics['ntp_loss']:.4f} flow={avg_metrics['flow_loss']:.4f} "
                               if "flow_loss" in avg_metrics else "") +
                            f"acc={log_payload['train/token_acc']:.4f} "
                            f"mask={log_payload['train/mask_ratio']:.3f} "
                            f"nf={log_payload['train/nonfinite_logits']:.2e} "
                            f"lr={log_payload['train/lr']:.2e} "
                            f"micro/s={steps_per_sec:.3f}"
                        )
                        accelerator.log(log_payload, step=step)
                        if accelerator.is_main_process and args.model_arch == "mot_gse":
                            with (output_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as metrics_file:
                                metrics_file.write(json.dumps({"step": step, **log_payload}) + "\n")
                        running_loss = 0.0
                        running_metric_sums = {}
                        running_metric_counts = {}
                        running_count = 0
                        last_log_time = time.time()

                    if (args.model_arch == "mot_gse" and args.mot_probe_every > 0
                            and (step == 1 or step % args.mot_probe_every == 0)):
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            run_mot_flow_probe(accelerator, model, codec, mot_probe_batch, args, output_dir, step)
                        accelerator.wait_for_everyone()

                    if valid_dataloader is not None and args.valid_every > 0 and step % args.valid_every == 0:
                        valid_metrics = run_validation(
                            accelerator=accelerator,
                            dataloader=valid_dataloader,
                            codec=codec,
                            model=model,
                            device=device,
                            args=args,
                        )
                        if valid_metrics:
                            accelerator.print(
                                f"valid step={step} loss={valid_metrics['valid/loss']:.4f} "
                                f"acc={valid_metrics['valid/token_acc']:.4f}"
                            )
                            accelerator.log(valid_metrics, step=step)

                    if args.save_every > 0 and step % args.save_every == 0:
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            ckpt_path = save_checkpoint(output_dir, step, model, optimizer, args, accelerator)
                            accelerator.print(f"saved checkpoint: {ckpt_path}")
                        accelerator.wait_for_everyone()

                    if step >= args.max_steps:
                        break

        if len(dataloader) == 0:
            raise RuntimeError("Dataloader is empty. Check --clean-audio, --batch-size, and --keep-last-batch.")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        ckpt_path = save_checkpoint(output_dir, step, model, optimizer, args, accelerator)
        accelerator.print(f"training done | final checkpoint: {ckpt_path}")
    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
