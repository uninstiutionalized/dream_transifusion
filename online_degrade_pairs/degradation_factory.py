from __future__ import annotations

from typing import Any

from .audio_degrader import AudioDegrader
from .audio_degrader_v2 import AudioDegraderV2
from .degradation_policy_v2 import DegradationPolicyV2


def build_degrader(
    args: Any,
    *,
    noise_pool=None,
    rir_pool=None,
    deterministic: bool = False,
):
    pipeline = str(getattr(args, "degradation_pipeline", "v1") or "v1").strip().lower()
    common_assets = dict(
        sample_rate=args.sample_rate,
        audio_channels=args.audio_channels,
        noise_paths=None if noise_pool is not None else args.noise_audio,
        rir_paths=None if rir_pool is not None else args.rir_audio,
        noise_pool=noise_pool,
        rir_pool=rir_pool,
        reverb_loudness_match=args.reverb_loudness_match,
        packet_duration_ms=args.packet_duration_ms,
        packet_fade_ms=args.packet_fade_ms,
        microphone_highpass_cutoffs=args.microphone_highpass_cutoffs,
        microphone_lowpass_cutoffs=args.microphone_lowpass_cutoffs,
    )
    if pipeline == "v2":
        policy_path = getattr(args, "degradation_config", None)
        if not policy_path:
            raise ValueError("degradation_pipeline=v2 requires degradation_config")
        policy = DegradationPolicyV2.from_yaml(
            policy_path,
            seed=int(getattr(args, "degradation_seed", args.seed)),
            deterministic=deterministic,
        )
        return AudioDegraderV2(policy=policy, **common_assets)
    if pipeline != "v1":
        raise ValueError(f"Unsupported degradation_pipeline={pipeline!r}; expected v1 or v2")
    return AudioDegrader(
        **common_assets,
        noise_prob=args.noise_prob,
        reverb_prob=args.reverb_prob,
        clip_prob=args.clip_prob,
        lowpass_prob=args.lowpass_prob,
        downsample_prob=args.downsample_prob,
        dynamic_eq_prob=args.dynamic_eq_prob,
        codec_prob=args.codec_prob,
        packet_loss_prob=args.packet_loss_prob,
        microphone_prob=args.microphone_prob,
        snr_db_range=(args.snr_min, args.snr_max),
        clip_range=(args.clip_min, args.clip_max),
        lowpass_cutoffs=args.lowpass_cutoffs,
        downsample_rates=args.downsample_rates,
        codec_profiles=args.codec_profiles,
        packet_loss_rate_range=(args.packet_loss_rate_min, args.packet_loss_rate_max),
        packet_max_burst=args.packet_max_burst,
        max_degradations=args.max_degradations,
    )
