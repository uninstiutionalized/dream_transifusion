from __future__ import annotations

import contextlib
import random
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torchaudio.functional as AF
import soundfile as sf

from .audio_degrader import AudioDegrader
from .audio_file_dataset import DEFAULT_AUDIO_EXTS
from .degradation_policy_v2 import DegradationPolicyV2
from .weighted_file_pool import WeightedFilePool


@contextlib.contextmanager
def _isolated_random_seed(seed: int):
    state = random.getstate()
    random.seed(int(seed))
    try:
        yield
    finally:
        random.setstate(state)


class AudioDegraderV2(AudioDegrader):
    """Scene-based V2 degrader using the proven V1 signal-processing effects."""

    def __init__(
        self,
        *,
        policy: DegradationPolicyV2,
        sample_rate: int,
        audio_channels: int = 1,
        noise_paths: str | Path | Sequence[str | Path] | None = None,
        rir_paths: str | Path | Sequence[str | Path] | None = None,
        noise_pool: WeightedFilePool | None = None,
        rir_pool: WeightedFilePool | None = None,
        reverb_loudness_match: bool = True,
        packet_duration_ms: int = 20,
        packet_fade_ms: float = 1.0,
        microphone_highpass_cutoffs: Sequence[int] = (60, 100, 150, 250),
        microphone_lowpass_cutoffs: Sequence[int] = (3500, 5000, 8000, 12000, 16000),
        normalize_output: bool = True,
        exts: Iterable[str] = DEFAULT_AUDIO_EXTS,
    ) -> None:
        self.policy = policy
        self.unsupported_codec_profiles = policy.restrict_codec_profiles(_supported_codec_profiles())
        effect_params = policy.effect_parameters
        lowpass_cutoffs = _flatten_int_options(effect_params.get("lowpass_cutoffs", {}), fallback=(4000, 8000, 12000))
        downsample_rates = _flatten_int_options(effect_params.get("downsample_rates", {}), fallback=(8000, 12000, 16000))
        codec_profiles = _flatten_str_options(effect_params.get("codec_profiles", {}), fallback=("mulaw_8k",))
        super().__init__(
            sample_rate=sample_rate,
            audio_channels=audio_channels,
            noise_paths=noise_paths,
            rir_paths=rir_paths,
            noise_pool=noise_pool,
            rir_pool=rir_pool,
            noise_prob=0.0,
            reverb_prob=0.0,
            clip_prob=0.0,
            lowpass_prob=0.0,
            downsample_prob=0.0,
            dynamic_eq_prob=0.0,
            codec_prob=0.0,
            packet_loss_prob=0.0,
            microphone_prob=0.0,
            lowpass_cutoffs=lowpass_cutoffs,
            downsample_rates=downsample_rates,
            codec_profiles=codec_profiles,
            packet_duration_ms=packet_duration_ms,
            packet_max_burst=1,
            packet_fade_ms=packet_fade_ms,
            microphone_highpass_cutoffs=microphone_highpass_cutoffs,
            microphone_lowpass_cutoffs=microphone_lowpass_cutoffs,
            normalize_output=normalize_output,
            reverb_loudness_match=reverb_loudness_match,
            exts=exts,
        )

    def _available_effects(self) -> set[str]:
        available = {"dynamic_eq", "clip", "packet_loss"}
        if self.noise_pool:
            available.add("noise")
        if self.rir_pool:
            available.add("reverb")
        if self.microphone_lowpass_cutoffs:
            available.add("microphone")
        if self.lowpass_cutoffs:
            available.add("lowpass")
        if self.downsample_rates:
            available.add("downsample")
        if self.codec_profiles:
            available.add("codec")
        return available

    def degrade(
        self,
        clean: torch.Tensor,
        return_info: bool = False,
        original_sample_rate: int | None = None,
        sample_key: str | None = None,
    ):
        if clean.ndim != 2:
            raise ValueError(f"Expected clean audio shaped [channels, samples], got {tuple(clean.shape)}")
        plan = self.policy.sample_plan(
            available_effects=self._available_effects(),
            original_sample_rate=original_sample_rate,
            sample_rate=self.sample_rate,
            sample_key=sample_key,
        )
        degraded = clean.detach().clone().to(torch.float32)
        info: dict[str, object] = {
            "applied": [],
            "pipeline_version": "v2",
            "scenario": plan.scenario,
            "difficulty": plan.difficulty,
            "plan_seed": plan.seed,
            "deterministic": self.policy.deterministic,
            "auxiliary_effect_count": len(plan.effects),
            "degradation_plan": plan.to_dict(),
            "sr_bandwidth_degrade_allowed": original_sample_rate is None or int(original_sample_rate) >= self.sample_rate,
            "original_sample_rate": None if original_sample_rate is None else int(original_sample_rate),
        }
        with _isolated_random_seed(plan.seed):
            degraded = self._execute_plan(degraded, plan.effects, plan.parameters, info)
        if self.normalize_output:
            peak = degraded.abs().amax().clamp_min(1e-8)
            if peak.item() > 1:
                degraded = degraded / peak
        degraded = torch.nan_to_num(degraded, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
        return (degraded, info) if return_info else degraded

    def _execute_plan(
        self,
        degraded: torch.Tensor,
        effects: Sequence[str],
        params: dict[str, object],
        info: dict[str, object],
    ) -> torch.Tensor:
        selected = set(effects)
        if "dynamic_eq" in selected:
            degraded, eq_info = self._apply_dynamic_eq(degraded)
            info["applied"].append("dynamic_eq")
            info["dynamic_eq"] = eq_info
        if "reverb" in selected:
            dry_rms = degraded.pow(2).mean().sqrt()
            degraded, rir_path = self._apply_reverb(degraded)
            wet_rms = degraded.pow(2).mean().sqrt()
            gain = 1.0
            if self.reverb_loudness_match and dry_rms.item() > 1e-8 and wet_rms.item() > 1e-8:
                gain = min(self.reverb_loudness_gain_max, float((dry_rms / wet_rms).item()))
                degraded = degraded * gain
            info["applied"].append("reverb")
            info.update({"rir_path": str(rir_path), "reverb_loudness_gain": gain})
        if "noise" in selected:
            snr_db = float(params["snr_db"])
            degraded, noise_path = self._add_noise(degraded, snr_db)
            info["applied"].append("noise")
            info.update({"noise_path": str(noise_path), "snr_db": snr_db})
        if "microphone" in selected:
            degraded, microphone_info = self._apply_microphone(degraded)
            info["applied"].append("microphone")
            info.update(microphone_info)
        if "clip" in selected:
            bound = float(params["clip_bound"])
            degraded = degraded.clamp(-bound, bound)
            info["applied"].append("clip")
            info["clip_bound"] = bound
        if "lowpass" in selected:
            cutoff = max(20, min(int(params["lowpass_cutoff"]), self.sample_rate // 2 - 100))
            degraded = AF.lowpass_biquad(degraded, self.sample_rate, cutoff)
            info["applied"].append("lowpass")
            info["lowpass_cutoff"] = cutoff
        if "downsample" in selected:
            target_rate = max(1000, min(int(params["downsample_rate"]), self.sample_rate))
            original_len = degraded.shape[-1]
            degraded = AF.resample(degraded, self.sample_rate, target_rate)
            degraded = AF.resample(degraded, target_rate, self.sample_rate)
            degraded = self._align_length(degraded, original_len)
            info["applied"].append("downsample")
            info["downsample_rate"] = target_rate
        if "codec" in selected:
            old_profiles = self.codec_profiles
            self.codec_profiles = (str(params["codec_profile"]),)
            try:
                degraded, codec_info = self._apply_codec(degraded)
            finally:
                self.codec_profiles = old_profiles
            info["applied"].append("codec")
            info.update(codec_info)
        if "packet_loss" in selected:
            old_range = self.packet_loss_rate_range
            old_burst = self.packet_max_burst
            rate = float(params["packet_loss_rate"])
            self.packet_loss_rate_range = (rate, rate)
            self.packet_max_burst = int(params["packet_max_burst"])
            try:
                degraded, packet_info = self._apply_packet_loss(degraded)
            finally:
                self.packet_loss_rate_range = old_range
                self.packet_max_burst = old_burst
            info["applied"].append("packet_loss")
            info.update(packet_info)
        return degraded


def _flatten_int_options(mapping: object, *, fallback: Sequence[int]) -> tuple[int, ...]:
    if not isinstance(mapping, dict):
        return tuple(int(value) for value in fallback)
    values = {int(value) for options in mapping.values() for value in options}
    return tuple(sorted(values)) or tuple(int(value) for value in fallback)


def _flatten_str_options(mapping: object, *, fallback: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(mapping, dict):
        return tuple(str(value) for value in fallback)
    values = {str(value) for options in mapping.values() for value in options}
    return tuple(sorted(values)) or tuple(str(value) for value in fallback)


def _supported_codec_profiles() -> set[str]:
    supported = {"mulaw_8k", "mulaw_16k", "pcm_6bit_16k", "pcm_8bit_24k"}
    checks = {
        "mp3_24k": ("MP3", "MPEG_LAYER_III"),
        "opus_16k": ("OGG", "OPUS"),
        "vorbis_24k": ("OGG", "VORBIS"),
    }
    for profile, (file_format, subtype) in checks.items():
        try:
            if sf.check_format(file_format, subtype):
                supported.add(profile)
        except Exception:
            continue
    return supported
