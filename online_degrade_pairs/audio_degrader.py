import random
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn.functional as TF
import torchaudio.functional as AF

from .audio_file_dataset import DEFAULT_AUDIO_EXTS, convert_channels, load_audio, scan_audio_files


_RIR_EXCLUDE_NAME_MARKERS = ("noise", "ambient")


def _next_power_of_two(value: int) -> int:
    return 1 << (max(1, value) - 1).bit_length()


def is_probable_rir_file(path: str | Path) -> bool:
    """Keep impulse responses and drop obvious noise recordings in mixed RIR packs."""
    name = Path(path).name.lower()
    return not any(marker in name for marker in _RIR_EXCLUDE_NAME_MARKERS)


class AudioDegrader:
    """Online clean-to-degraded audio augmentation.

    The degrader is intentionally independent from model metadata. It accepts a
    clean waveform tensor shaped [channels, samples] and returns a degraded
    waveform with the same shape.
    """

    def __init__(
        self,
        sample_rate: int,
        audio_channels: int = 1,
        noise_paths: str | Path | Sequence[str | Path] | None = None,
        rir_paths: str | Path | Sequence[str | Path] | None = None,
        noise_prob: float = 0.9,
        reverb_prob: float = 0.5,
        clip_prob: float = 0.5,
        lowpass_prob: float = 0.25,
        downsample_prob: float = 0.25,
        dynamic_eq_prob: float = 0.5,
        snr_db_range: tuple[float, float] = (-5.0, 20.0),
        clip_range: tuple[float, float] = (0.06, 0.9),
        lowpass_cutoffs: Sequence[int] = (1000, 2000, 4000, 8000, 12000, 16000),
        downsample_rates: Sequence[int] = (2000, 4000, 8000, 12000, 16000, 24000, 32000),
        max_degradations: int = 0,
        normalize_output: bool = True,
        reverb_loudness_match: bool = True,
        reverb_loudness_gain_max: float = 16.0,
        exts: Iterable[str] = DEFAULT_AUDIO_EXTS,
    ) -> None:
        self.sample_rate = sample_rate
        self.audio_channels = audio_channels
        self.noise_files = scan_audio_files(noise_paths, exts=exts) if noise_paths is not None else []
        raw_rir_files = scan_audio_files(rir_paths, exts=exts) if rir_paths is not None else []
        self.rir_files = [path for path in raw_rir_files if is_probable_rir_file(path)]
        self.skipped_rir_files = [path for path in raw_rir_files if not is_probable_rir_file(path)]

        self.noise_prob = noise_prob
        self.reverb_prob = reverb_prob
        self.clip_prob = clip_prob
        self.lowpass_prob = lowpass_prob
        self.downsample_prob = downsample_prob
        self.dynamic_eq_prob = dynamic_eq_prob
        self.snr_db_range = snr_db_range
        self.clip_range = clip_range
        self.lowpass_cutoffs = tuple(lowpass_cutoffs)
        self.downsample_rates = tuple(downsample_rates)
        self.max_degradations = int(max_degradations)
        self.normalize_output = normalize_output
        self.reverb_loudness_match = bool(reverb_loudness_match)
        self.reverb_loudness_gain_max = max(1.0, float(reverb_loudness_gain_max))

    def __call__(self, clean: torch.Tensor, return_info: bool = False):
        return self.degrade(clean, return_info=return_info)

    def degrade(self, clean: torch.Tensor, return_info: bool = False):
        if clean.ndim != 2:
            raise ValueError(f"Expected clean audio shaped [channels, samples], got {tuple(clean.shape)}")

        degraded = clean.detach().clone().to(torch.float32)
        info: dict[str, object] = {"applied": []}

        def can_apply_more() -> bool:
            return self.max_degradations <= 0 or len(info["applied"]) < self.max_degradations

        if can_apply_more() and random.random() < self.dynamic_eq_prob:
            degraded, eq_info = self._apply_dynamic_eq(degraded)
            info["applied"].append("dynamic_eq")
            info["dynamic_eq"] = eq_info

        if can_apply_more() and self.rir_files and random.random() < self.reverb_prob:
            dry_rms = degraded.pow(2).mean().sqrt()
            degraded, rir_path = self._apply_reverb(degraded)
            wet_rms = degraded.pow(2).mean().sqrt()
            gain = 1.0
            if self.reverb_loudness_match and dry_rms.item() > 1e-8 and wet_rms.item() > 1e-8:
                gain = min(self.reverb_loudness_gain_max, float((dry_rms / wet_rms).item()))
                degraded = degraded * gain
            info["applied"].append("reverb")
            info["rir_path"] = str(rir_path)
            info["reverb_loudness_match"] = self.reverb_loudness_match
            info["reverb_rms_before"] = float(dry_rms.item())
            info["reverb_rms_after"] = float(wet_rms.item())
            info["reverb_loudness_gain"] = gain

        if can_apply_more() and self.noise_files and random.random() < self.noise_prob:
            snr_db = random.uniform(*self.snr_db_range)
            degraded, noise_path = self._add_noise(degraded, snr_db)
            info["applied"].append("noise")
            info["noise_path"] = str(noise_path)
            info["snr_db"] = snr_db

        if can_apply_more() and random.random() < self.clip_prob:
            bound = random.uniform(*self.clip_range)
            degraded = degraded.clamp(-bound, bound)
            info["applied"].append("clip")
            info["clip_bound"] = bound

        if can_apply_more() and self.lowpass_cutoffs and random.random() < self.lowpass_prob:
            cutoff = int(random.choice(self.lowpass_cutoffs))
            cutoff = max(20, min(cutoff, self.sample_rate // 2 - 100))
            degraded = AF.lowpass_biquad(degraded, self.sample_rate, cutoff)
            info["applied"].append("lowpass")
            info["lowpass_cutoff"] = cutoff

        if can_apply_more() and self.downsample_rates and random.random() < self.downsample_prob:
            target_rate = int(random.choice(self.downsample_rates))
            target_rate = max(1000, min(target_rate, self.sample_rate))
            original_len = degraded.shape[-1]
            degraded = AF.resample(degraded, self.sample_rate, target_rate)
            degraded = AF.resample(degraded, target_rate, self.sample_rate)
            degraded = self._align_length(degraded, original_len)
            info["applied"].append("downsample")
            info["downsample_rate"] = target_rate

        if self.normalize_output:
            peak = degraded.abs().amax().clamp_min(1e-8)
            if peak.item() > 1:
                degraded = degraded / peak

        degraded = torch.nan_to_num(degraded, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
        return (degraded, info) if return_info else degraded

    def _load_random_audio(self, files: Sequence[Path], target_channels: int) -> tuple[torch.Tensor, Path]:
        path = random.choice(files)
        audio, in_sr = load_audio(path)
        if in_sr != self.sample_rate:
            audio = AF.resample(audio, in_sr, self.sample_rate)
        audio = convert_channels(audio, target_channels)
        return audio, path

    def _fit_length(self, audio: torch.Tensor, length: int) -> torch.Tensor:
        if audio.shape[-1] == length:
            return audio

        if audio.shape[-1] > length:
            start = random.randint(0, audio.shape[-1] - length)
            return audio[:, start:start + length]

        repeats = (length + audio.shape[-1] - 1) // max(1, audio.shape[-1])
        audio = audio.repeat(1, repeats)
        return audio[:, :length]

    def _align_length(self, audio: torch.Tensor, length: int) -> torch.Tensor:
        if audio.shape[-1] > length:
            return audio[:, :length]
        if audio.shape[-1] < length:
            return TF.pad(audio, (0, length - audio.shape[-1]))
        return audio

    def _add_noise(self, clean: torch.Tensor, snr_db: float) -> tuple[torch.Tensor, Path]:
        noise, noise_path = self._load_random_audio(self.noise_files, clean.shape[0])
        noise = self._fit_length(noise, clean.shape[-1]).to(clean.device)

        clean_power = clean.pow(2).mean().clamp_min(1e-12)
        noise_power = noise.pow(2).mean().clamp_min(1e-12)
        desired_noise_power = clean_power / (10 ** (snr_db / 10))
        scaled_noise = noise * torch.sqrt(desired_noise_power / noise_power)
        return clean + scaled_noise, noise_path

    def _apply_reverb(self, clean: torch.Tensor) -> tuple[torch.Tensor, Path]:
        rir, rir_path = self._load_random_audio(self.rir_files, 1)
        rir = rir[0].to(clean.device)
        peak = int(rir.abs().argmax().item()) if rir.numel() else 0

        full_len = clean.shape[-1] + rir.numel() - 1
        fft_len = _next_power_of_two(full_len)
        clean_f = torch.fft.rfft(clean, n=fft_len, dim=-1)
        rir_f = torch.fft.rfft(rir.to(device=clean.device, dtype=clean.dtype), n=fft_len, dim=-1)
        convolved = torch.fft.irfft(clean_f * rir_f.unsqueeze(0), n=fft_len, dim=-1)[..., :full_len]
        convolved = convolved[..., peak:peak + clean.shape[-1]]
        return self._align_length(convolved, clean.shape[-1]), rir_path

    def _apply_dynamic_eq(self, audio: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, object]]]:
        output = audio.clone()
        window_samples = int(self.sample_rate * 1.0)
        max_center = max(100.0, min(12000.0, self.sample_rate / 2 - 100.0))
        windows = []

        for start in range(0, output.shape[-1], window_samples):
            end = min(start + window_samples, output.shape[-1])
            segment = output[:, start:end]
            bands = []

            for _ in range(random.randint(1, 3)):
                center = random.uniform(10.0, max_center)
                gain = random.uniform(-5.0, 5.0)
                q = random.uniform(0.5, 2.0)
                segment = AF.equalizer_biquad(segment, self.sample_rate, center, gain, q)
                bands.append({"center": center, "gain": gain, "q": q})

            output[:, start:end] = segment
            windows.append({"start": start, "end": end, "bands": bands})

        return output, windows
