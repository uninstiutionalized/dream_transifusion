"""SenSE Appendix B.2 serial simulator (CPU, called in data workers).

Probabilities/ranges come from the paper; RIR alignment, whole-waveform SNR,
and shared amplitude augmentation follow the released dataset.py helpers.
"""

from __future__ import annotations

import math
import random
from functools import lru_cache

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from scipy.signal import fftconvolve


@lru_cache(maxsize=32)
def _resampler(source_rate, target_rate):
    return torchaudio.transforms.Resample(source_rate, target_rate)


def resample(wave, source_rate, target_rate):
    if source_rate == target_rate:
        return wave
    return _resampler(int(source_rate), int(target_rate))(wave)


def read_audio(path, sample_rate=24000):
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    wave = torch.from_numpy(audio.mean(axis=1).copy())
    if not wave.numel() or not torch.isfinite(wave).all():
        raise ValueError(f"Empty/nonfinite audio: {path}")
    return resample(wave, rate, sample_rate)


def align_noise(noise, length, rng):
    if noise.numel() > length:
        start = rng.randrange(noise.numel() - length + 1)
        return noise[start : start + length], start
    return noise.repeat(math.ceil(length / noise.numel()))[:length], 0


def mix_at_snr(speech, noise, snr_db):
    """Whole-waveform power ratio, as in the public mixing helper."""
    speech_power, noise_power = speech.square().mean(), noise.square().mean()
    if speech_power <= 0 or noise_power <= 0:
        raise ValueError("Cannot define an SNR for silent speech/noise")
    scale = (speech_power / (noise_power * 10 ** (snr_db / 10))).sqrt()
    return speech + noise * scale, float(scale)


class PaperDegrader:
    def __init__(self, config, noise_paths, rir_paths, sample_rate=24000):
        self.config = dict(config)
        self.noise_paths, self.rir_paths = noise_paths, rir_paths
        self.sample_rate = sample_rate
        for name in ("reverb_prob", "clip_prob", "bandwidth_prob", "noise_prob"):
            if not 0 <= self.config[name] <= 1:
                raise ValueError(f"Invalid {name}")
        for name in ("clip_range", "snr_db", "amplitude_range"):
            low, high = self.config[name]
            if not math.isfinite(low + high) or low > high:
                raise ValueError(f"Invalid {name}")
        if self.config["clip_range"][0] <= 0 or self.config["amplitude_range"][0] <= 0:
            raise ValueError("Clipping/amplitude bounds must be positive")
        if not self.config["bandwidth_rates"] or any(
            rate <= 0 or rate > sample_rate for rate in self.config["bandwidth_rates"]
        ):
            raise ValueError("Invalid bandwidth rates")
        if self.config["noise_prob"] and not len(noise_paths):
            raise ValueError("Noise inventory is empty")
        if self.config["reverb_prob"] and not len(rir_paths):
            raise ValueError("RIR inventory is empty")

    def __call__(self, clean, rng: random.Random):
        degraded = clean.clone()
        info = {"order": [], "noise": None, "rir": None}
        cfg = self.config
        if rng.random() < cfg["reverb_prob"]:
            path = self.rir_paths[rng.randrange(len(self.rir_paths))]
            rir = read_audio(path, self.sample_rate)
            start = max(0, int(rir.abs().argmax()) - int(0.001 * self.sample_rate))
            wet = torch.from_numpy(fftconvolve(degraded.numpy(), rir.numpy()).copy())
            degraded = wet[start : start + clean.numel()]
            if degraded.abs().max() <= 0:
                raise ValueError(f"Silent RIR output: {path}")
            degraded = degraded * (0.5 / degraded.abs().max())
            info.update(rir=str(path), rir_start=start)
            info["order"].append("reverb")
        if rng.random() < cfg["clip_prob"]:
            threshold = rng.uniform(*cfg["clip_range"])
            degraded = degraded.clamp(-threshold, threshold)
            info["clip_threshold"] = threshold
            info["order"].append("clip")
        if rng.random() < cfg["bandwidth_prob"]:
            rate = rng.choice(cfg["bandwidth_rates"])
            degraded = resample(resample(degraded, self.sample_rate, rate), rate, self.sample_rate)
            degraded = F.pad(degraded, (0, max(0, clean.numel() - degraded.numel())))[: clean.numel()]
            info["bandwidth_rate"] = rate
            info["order"].append("bandwidth")
        if rng.random() < cfg["noise_prob"]:
            # Reject silent noise explicitly; record retries rather than silently
            # turning an intended noisy example into a clean example.
            for attempt in range(16):
                path = self.noise_paths[rng.randrange(len(self.noise_paths))]
                noise, offset = align_noise(read_audio(path, self.sample_rate), clean.numel(), rng)
                if noise.square().mean() > 0:
                    break
            else:
                raise ValueError("16 consecutive silent noise segments")
            snr = rng.uniform(*cfg["snr_db"])
            degraded, scale = mix_at_snr(degraded, noise, snr)
            info.update(
                noise=str(path), noise_offset=offset, snr_db=snr, noise_scale=scale, silent_noise_retries=attempt
            )
            info["order"].append("noise")
        peak = max(float(clean.abs().max()), float(degraded.abs().max()), 1.0)
        amplitude = rng.uniform(*cfg["amplitude_range"])
        scale = amplitude / peak
        info.update(amplitude=amplitude, common_scale=scale)
        return clean * scale, degraded * scale, info
