from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import train as dream_train


def build_parser() -> argparse.ArgumentParser:
    parser = dream_train._build_parser()
    parser.description = "Train Native Audio AR with next-token prediction."
    ar = parser.add_argument_group("native ar")
    ar.add_argument("--ar-hidden-size", type=int, default=768)
    ar.add_argument("--ar-num-layers", type=int, default=19)
    ar.add_argument("--ar-num-attention-heads", type=int, default=12)
    ar.add_argument("--ar-num-key-value-heads", type=int, default=4)
    ar.add_argument("--ar-intermediate-size", type=int, default=3008)
    ar.add_argument("--ar-rope-theta", type=float, default=1_000_000.0)
    ar.add_argument("--ar-attention-dropout", type=float, default=0.0)
    ar.add_argument("--ar-max-position-embeddings", type=int, default=4096)
    ar.add_argument(
        "--token-length-slack",
        type=float,
        default=1.2,
        help="Inference-only cap multiplier over duration-derived token length.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None)
    config_args, _ = config_parser.parse_known_args(argv)

    config_defaults = dream_train._load_config_defaults(config_args.config, parser)
    if config_defaults:
        parser.set_defaults(**config_defaults)

    args = parser.parse_args(argv)
    if args.variable_length and argv is not None and "--variable-length" in argv and "--seconds" not in argv:
        args.seconds = 30.0
    elif args.variable_length and argv is None and "--variable-length" in sys.argv and "--seconds" not in sys.argv:
        args.seconds = 30.0
    if args.length_bucketing and not args.variable_length:
        parser.error("--length-bucketing requires --variable-length")
    if not args.clean_audio and not args.clean_sources:
        parser.error("missing required clean data: provide --clean-audio or clean_sources via --data-config/--config.")
    if args.asr_probability > 0:
        parser.error("Native AR training does not support auxiliary ASR")
    backend = str(getattr(args, "audio_backend", "wavtokenizer") or "wavtokenizer").strip().lower()
    if backend == "wavtokenizer":
        required = [
            ("--wavtokenizer-config", args.wavtokenizer_config),
            ("--wavtokenizer-ckpt", args.wavtokenizer_ckpt),
        ]
        if args.audio_token_rate is None:
            args.audio_token_rate = 75.0
    elif backend == "s3_sense":
        required = []
        if args.audio_token_rate is None:
            args.audio_token_rate = 50.0
    else:
        parser.error(f"unsupported --audio-backend={backend!r}")
    missing = [flag for flag, value in required if not value]
    if missing:
        parser.error(f"missing required argument(s): {', '.join(missing)}. Provide them on CLI or in --config.")
    args.model_arch = "native_audio_ar"
    args.no_text_prompt = True
    return args


def ar_model_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return dict(
        hidden_size=args.ar_hidden_size,
        num_layers=args.ar_num_layers,
        num_attention_heads=args.ar_num_attention_heads,
        num_key_value_heads=args.ar_num_key_value_heads,
        intermediate_size=args.ar_intermediate_size,
        rope_theta=args.ar_rope_theta,
        attention_dropout=args.ar_attention_dropout,
        max_position_embeddings=args.ar_max_position_embeddings,
    )


def build_native_audio_ar(args: argparse.Namespace):
    from enhance_ar.model import NativeAudioAR

    common = dict(
        wavlm_path=args.wavlm_path,
        wavlm_sample_rate=args.wavlm_sample_rate,
        wavlm_layer_weighting=args.wavlm_layer_weighting,
        wavlm_layer_weighting_init=args.wavlm_layer_weighting_init,
        whisper_path=args.whisper_path,
        whisper_sample_rate=args.whisper_sample_rate,
        whisper_layer_weighting=args.whisper_layer_weighting,
        whisper_layer_weighting_init=args.whisper_layer_weighting_init,
        audio_codebook_size=args.audio_codebook_size,
        condition_mode=args.condition_mode,
        semantic_backbone=args.semantic_backbone,
        fusion_mode=args.fusion_mode,
        condition_time_mode=args.condition_time_mode,
        condition_rate_hz=args.condition_rate_hz,
        fusion_hidden_size=args.fusion_hidden_size,
        fusion_num_layers=args.fusion_num_layers,
        fusion_num_heads=args.fusion_num_heads,
        fusion_ffn_size=args.fusion_ffn_size,
        condition_dropout=args.condition_dropout,
        sample_rate=args.sample_rate,
        mel_n_fft=args.mel_n_fft,
        mel_hop_length=args.mel_hop_length,
        mel_n_mels=args.mel_n_mels,
        torch_dtype=dream_train.torch_dtype(args.dtype),
    )
    return NativeAudioAR(**common, **ar_model_kwargs(args))
