import io
import math
import random
from pathlib import Path
from typing import Iterable, Sequence

import soundfile as sf
import torch
import torch.nn.functional as TF
import torchaudio.functional as AF

from .audio_file_dataset import DEFAULT_AUDIO_EXTS, convert_channels, load_audio, scan_audio_files
from .weighted_file_pool import WeightedFilePool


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
        noise_pool: WeightedFilePool | None = None,
        rir_pool: WeightedFilePool | None = None,
        noise_prob: float = 0.9,
        reverb_prob: float = 0.5,
        clip_prob: float = 0.5,
        lowpass_prob: float = 0.25,
        downsample_prob: float = 0.25,
        dynamic_eq_prob: float = 0.5,
        codec_prob: float = 0.0,
        packet_loss_prob: float = 0.0,
        microphone_prob: float = 0.0,
        snr_db_range: tuple[float, float] = (-5.0, 20.0),
        clip_range: tuple[float, float] = (0.06, 0.9),
        lowpass_cutoffs: Sequence[int] = (1000, 2000, 4000, 8000, 12000, 16000),
        downsample_rates: Sequence[int] = (2000, 4000, 8000, 12000, 16000, 24000, 32000),
        codec_profiles: Sequence[str] = ("mp3_24k", "opus_16k", "mulaw_8k", "pcm_6bit_16k"),
        packet_loss_rate_range: tuple[float, float] = (0.02, 0.12),
        packet_duration_ms: int = 20,
        packet_max_burst: int = 4,
        packet_fade_ms: float = 1.0,
        microphone_highpass_cutoffs: Sequence[int] = (60, 100, 150, 250),
        microphone_lowpass_cutoffs: Sequence[int] = (3500, 5000, 8000, 12000, 16000),
        max_degradations: int = 0,
        normalize_output: bool = True,
        reverb_loudness_match: bool = True,
        reverb_loudness_gain_max: float = 16.0,
        exts: Iterable[str] = DEFAULT_AUDIO_EXTS,
    ) -> None:
        self.sample_rate = sample_rate
        self.audio_channels = audio_channels
        if noise_pool is not None:
            self.noise_pool = noise_pool
            self.noise_files = noise_pool.all_files()
        elif noise_paths is not None:
            self.noise_files = scan_audio_files(noise_paths, exts=exts)
            self.noise_pool = WeightedFilePool([("legacy_noise", self.noise_files, 1.0)]) if self.noise_files else WeightedFilePool([])
        else:
            self.noise_files = []
            self.noise_pool = WeightedFilePool([])

        if rir_pool is not None:
            self.rir_pool = rir_pool
            self.rir_files = rir_pool.all_files()
            self.skipped_rir_files = []
        elif rir_paths is not None:
            raw_rir_files = scan_audio_files(rir_paths, exts=exts)
            self.rir_files = [path for path in raw_rir_files if is_probable_rir_file(path)]
            self.skipped_rir_files = [path for path in raw_rir_files if not is_probable_rir_file(path)]
            self.rir_pool = WeightedFilePool([("legacy_rir", self.rir_files, 1.0)]) if self.rir_files else WeightedFilePool([])
        else:
            self.rir_files = []
            self.skipped_rir_files = []
            self.rir_pool = WeightedFilePool([])

        self.noise_prob = noise_prob
        self.reverb_prob = reverb_prob
        self.clip_prob = clip_prob
        self.lowpass_prob = lowpass_prob
        self.downsample_prob = downsample_prob
        self.dynamic_eq_prob = dynamic_eq_prob
        self.codec_prob = codec_prob
        self.packet_loss_prob = packet_loss_prob
        self.microphone_prob = microphone_prob
        self.snr_db_range = snr_db_range
        self.clip_range = clip_range
        self.lowpass_cutoffs = tuple(lowpass_cutoffs)
        self.downsample_rates = tuple(downsample_rates)
        self.codec_profiles = tuple(str(profile) for profile in codec_profiles)
        self.packet_loss_rate_range = packet_loss_rate_range
        self.packet_duration_ms = int(packet_duration_ms)
        self.packet_max_burst = int(packet_max_burst)
        self.packet_fade_ms = float(packet_fade_ms)
        self.microphone_highpass_cutoffs = tuple(microphone_highpass_cutoffs)
        self.microphone_lowpass_cutoffs = tuple(microphone_lowpass_cutoffs)
        self.max_degradations = int(max_degradations)
        self.normalize_output = normalize_output
        self.reverb_loudness_match = bool(reverb_loudness_match)
        self.reverb_loudness_gain_max = max(1.0, float(reverb_loudness_gain_max))
        self._validate_config()

    def __call__(
        self,
        clean: torch.Tensor,
        return_info: bool = False,
        original_sample_rate: int | None = None,
        sample_key: str | None = None,
    ):
        return self.degrade(
            clean,
            return_info=return_info,
            original_sample_rate=original_sample_rate,
            sample_key=sample_key,
        )

    def degrade(
        self,
        clean: torch.Tensor,
        return_info: bool = False,
        original_sample_rate: int | None = None,
        sample_key: str | None = None,
    ):
        if clean.ndim != 2:
            raise ValueError(f"Expected clean audio shaped [channels, samples], got {tuple(clean.shape)}")

        degraded = clean.detach().clone().to(torch.float32)
        bandwidth_ok = original_sample_rate is None or int(original_sample_rate) >= int(self.sample_rate)
        info: dict[str, object] = {
            "applied": [],
            "sr_bandwidth_degrade_allowed": bool(bandwidth_ok),
            "original_sample_rate": None if original_sample_rate is None else int(original_sample_rate),
        }
        selected = self._sample_effects(allow_bandwidth_degrade=bandwidth_ok)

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
            info["rir_path"] = str(rir_path)
            info["reverb_loudness_match"] = self.reverb_loudness_match
            info["reverb_rms_before"] = float(dry_rms.item())
            info["reverb_rms_after"] = float(wet_rms.item())
            info["reverb_loudness_gain"] = gain

        if "noise" in selected:
            snr_db = random.uniform(*self.snr_db_range)
            degraded, noise_path = self._add_noise(degraded, snr_db)
            info["applied"].append("noise")
            info["noise_path"] = str(noise_path)
            info["snr_db"] = snr_db

        if "microphone" in selected:
            degraded, microphone_info = self._apply_microphone(degraded)
            info["applied"].append("microphone")
            info.update(microphone_info)

        if "clip" in selected:
            bound = random.uniform(*self.clip_range)
            degraded = degraded.clamp(-bound, bound)
            info["applied"].append("clip")
            info["clip_bound"] = bound

        if "lowpass" in selected:
            cutoff = int(random.choice(self.lowpass_cutoffs))
            cutoff = max(20, min(cutoff, self.sample_rate // 2 - 100))
            degraded = AF.lowpass_biquad(degraded, self.sample_rate, cutoff)
            info["applied"].append("lowpass")
            info["lowpass_cutoff"] = cutoff

        if "downsample" in selected:
            target_rate = int(random.choice(self.downsample_rates))
            target_rate = max(1000, min(target_rate, self.sample_rate))
            original_len = degraded.shape[-1]
            degraded = AF.resample(degraded, self.sample_rate, target_rate)
            degraded = AF.resample(degraded, target_rate, self.sample_rate)
            degraded = self._align_length(degraded, original_len)
            info["applied"].append("downsample")
            info["downsample_rate"] = target_rate

        if "codec" in selected:
            degraded, codec_info = self._apply_codec(degraded)
            info["applied"].append("codec")
            info.update(codec_info)

        if "packet_loss" in selected:
            degraded, packet_info = self._apply_packet_loss(degraded)
            info["applied"].append("packet_loss")
            info.update(packet_info)

        if self.normalize_output:
            peak = degraded.abs().amax().clamp_min(1e-8)
            if peak.item() > 1:
                degraded = degraded / peak

        degraded = torch.nan_to_num(degraded, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
        return (degraded, info) if return_info else degraded

    def _validate_config(self) -> None:
        probabilities = {
            "noise_prob": self.noise_prob,
            "reverb_prob": self.reverb_prob,
            "clip_prob": self.clip_prob,
            "lowpass_prob": self.lowpass_prob,
            "downsample_prob": self.downsample_prob,
            "dynamic_eq_prob": self.dynamic_eq_prob,
            "codec_prob": self.codec_prob,
            "packet_loss_prob": self.packet_loss_prob,
            "microphone_prob": self.microphone_prob,
        }
        for name, value in probabilities.items():
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if not 0.0 <= self.packet_loss_rate_range[0] <= self.packet_loss_rate_range[1] < 1.0:
            raise ValueError("packet_loss_rate_range must satisfy 0 <= min <= max < 1")
        if self.packet_duration_ms <= 0 or self.packet_max_burst <= 0 or self.packet_fade_ms < 0:
            raise ValueError("Packet duration/burst must be positive and fade must be non-negative")
        valid_profiles = {
            "mp3_24k",
            "opus_16k",
            "vorbis_24k",
            "mulaw_8k",
            "mulaw_16k",
            "pcm_6bit_16k",
            "pcm_8bit_24k",
        }
        unknown_profiles = sorted(set(self.codec_profiles) - valid_profiles)
        if unknown_profiles:
            raise ValueError(f"Unsupported codec profile(s): {', '.join(unknown_profiles)}")
        if self.codec_prob > 0 and not self.codec_profiles:
            raise ValueError("codec_profiles cannot be empty when codec_prob > 0")

    def _sample_effects(self, *, allow_bandwidth_degrade: bool = True) -> set[str]:
        candidates = []
        effects = (
            ("dynamic_eq", self.dynamic_eq_prob, True),
            ("reverb", self.reverb_prob, bool(self.rir_pool)),
            ("noise", self.noise_prob, bool(self.noise_pool)),
            ("microphone", self.microphone_prob, bool(self.microphone_lowpass_cutoffs)),
            ("clip", self.clip_prob, True),
            ("lowpass", self.lowpass_prob, bool(self.lowpass_cutoffs) and allow_bandwidth_degrade),
            ("downsample", self.downsample_prob, bool(self.downsample_rates) and allow_bandwidth_degrade),
            ("codec", self.codec_prob, bool(self.codec_profiles)),
            ("packet_loss", self.packet_loss_prob, True),
        )
        for name, probability, available in effects:
            if available and random.random() < probability:
                candidates.append(name)
        if self.max_degradations > 0 and len(candidates) > self.max_degradations:
            candidates = random.sample(candidates, self.max_degradations)
        return set(candidates)

    def _load_random_audio(self, files: Sequence[Path], target_channels: int) -> tuple[torch.Tensor, Path]:
        path = random.choice(files)
        return self._load_audio_path(path, target_channels)

    def _load_audio_path(self, path: Path, target_channels: int) -> tuple[torch.Tensor, Path]:
        audio, in_sr = load_audio(path)
        if in_sr != self.sample_rate:
            audio = AF.resample(audio, in_sr, self.sample_rate)
        audio = convert_channels(audio, target_channels)
        return audio, path

    def _load_pool_audio(self, pool: WeightedFilePool, target_channels: int) -> tuple[torch.Tensor, Path, str]:
        path, source_name = pool.sample()
        audio, path = self._load_audio_path(path, target_channels)
        return audio, path, source_name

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
        noise, noise_path, _source = self._load_pool_audio(self.noise_pool, clean.shape[0])
        noise = self._fit_length(noise, clean.shape[-1]).to(clean.device)

        clean_power = self._active_power(clean)
        noise_power = self._active_power(noise)
        desired_noise_power = clean_power / (10 ** (snr_db / 10))
        scaled_noise = noise * torch.sqrt(desired_noise_power / noise_power)
        return clean + scaled_noise, noise_path

    def _active_power(self, audio: torch.Tensor) -> torch.Tensor:
        magnitude = audio.abs()
        peak = magnitude.amax().clamp_min(1e-12)
        active = magnitude >= peak * 0.01
        if int(active.sum().item()) >= 32:
            return audio[active].pow(2).mean().clamp_min(1e-12)
        return audio.pow(2).mean().clamp_min(1e-12)

    def _apply_reverb(self, clean: torch.Tensor) -> tuple[torch.Tensor, Path]:
        rir, rir_path, _source = self._load_pool_audio(self.rir_pool, 1)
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
        max_center = max(100.0, min(12000.0, self.sample_rate / 2 - 100.0))
        bands = []
        for _ in range(random.randint(1, 3)):
            center = 10 ** random.uniform(math.log10(40.0), math.log10(max_center))
            gain = random.uniform(-5.0, 5.0)
            q = random.uniform(0.5, 2.0)
            output = AF.equalizer_biquad(output, self.sample_rate, center, gain, q)
            bands.append({"center": center, "gain": gain, "q": q})
        return output, [{"start": 0, "end": output.shape[-1], "bands": bands}]

    def _apply_microphone(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, object]]:
        output = audio
        nyquist_margin = self.sample_rate // 2 - 100
        highpass = int(random.choice(self.microphone_highpass_cutoffs)) if self.microphone_highpass_cutoffs else 0
        lowpass = int(random.choice(self.microphone_lowpass_cutoffs))
        highpass = max(20, min(highpass, nyquist_margin)) if highpass > 0 else 0
        lowpass = max(highpass + 100, min(lowpass, nyquist_margin))
        if highpass > 0:
            output = AF.highpass_biquad(output, self.sample_rate, highpass)
        output = AF.lowpass_biquad(output, self.sample_rate, lowpass)

        bands = []
        max_center = max(200.0, min(float(lowpass), float(nyquist_margin)))
        for _ in range(random.randint(1, 2)):
            center = 10 ** random.uniform(math.log10(100.0), math.log10(max_center))
            gain = random.uniform(-7.0, 5.0)
            q = random.uniform(0.4, 1.4)
            output = AF.equalizer_biquad(output, self.sample_rate, center, gain, q)
            bands.append({"center": center, "gain": gain, "q": q})

        drive = random.uniform(1.0, 2.0)
        saturated = torch.tanh(output * drive) / math.tanh(drive)
        output = output * 0.75 + saturated * 0.25
        return output, {
            "microphone_highpass_hz": highpass,
            "microphone_lowpass_hz": lowpass,
            "microphone_drive": drive,
            "microphone_eq": bands,
        }

    def _apply_codec(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, object]]:
        profile = random.choice(self.codec_profiles)
        original_len = audio.shape[-1]
        file_codec = None
        if profile == "mp3_24k":
            target_rate, codec_kind, bits = 24000, "mp3", None
            file_codec = ("MP3", "MPEG_LAYER_III")
        elif profile == "opus_16k":
            target_rate, codec_kind, bits = 16000, "opus", None
            file_codec = ("OGG", "OPUS")
        elif profile == "vorbis_24k":
            target_rate, codec_kind, bits = 24000, "vorbis", None
            file_codec = ("OGG", "VORBIS")
        elif profile == "mulaw_8k":
            target_rate, codec_kind, bits = 8000, "mulaw", 8
        elif profile == "mulaw_16k":
            target_rate, codec_kind, bits = 16000, "mulaw", 8
        elif profile == "pcm_6bit_16k":
            target_rate, codec_kind, bits = 16000, "pcm", 6
        else:
            target_rate, codec_kind, bits = 24000, "pcm", 8

        target_rate = min(target_rate, self.sample_rate)
        output = AF.resample(audio, self.sample_rate, target_rate) if target_rate != self.sample_rate else audio
        output = output.clamp(-1.0, 1.0)
        if file_codec is not None:
            buffer = io.BytesIO()
            sf.write(
                buffer,
                output.detach().cpu().transpose(0, 1).numpy(),
                target_rate,
                format=file_codec[0],
                subtype=file_codec[1],
            )
            buffer.seek(0)
            decoded, decoded_rate = sf.read(buffer, dtype="float32", always_2d=True)
            if decoded_rate != target_rate:
                raise RuntimeError(f"Codec returned unexpected sample rate: {decoded_rate} != {target_rate}")
            output = torch.from_numpy(decoded.T.copy()).to(device=audio.device, dtype=audio.dtype)
        elif codec_kind == "mulaw":
            output = AF.mu_law_decoding(AF.mu_law_encoding(output, 256), 256)
        else:
            levels = (1 << bits) - 1
            output = torch.round((output + 1.0) * 0.5 * levels) / levels * 2.0 - 1.0
        if target_rate != self.sample_rate:
            output = AF.resample(output, target_rate, self.sample_rate)
        output = self._align_length(output, original_len)
        return output, {
            "codec_profile": profile,
            "codec_rate": target_rate,
            "codec_bits": bits,
        }

    def _apply_packet_loss(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, object]]:
        packet_samples = max(1, int(round(self.sample_rate * self.packet_duration_ms / 1000.0)))
        num_packets = max(1, math.ceil(audio.shape[-1] / packet_samples))
        requested_rate = random.uniform(*self.packet_loss_rate_range)
        target_packets = min(num_packets, max(1, int(round(num_packets * requested_rate))))
        lost_packets: set[int] = set()
        attempts = 0
        while len(lost_packets) < target_packets and attempts < num_packets * 4:
            start = random.randrange(num_packets)
            burst = random.randint(1, self.packet_max_burst)
            for packet_index in range(start, min(num_packets, start + burst)):
                lost_packets.add(packet_index)
                if len(lost_packets) >= target_packets:
                    break
            attempts += 1

        mask = torch.ones(audio.shape[-1], device=audio.device, dtype=audio.dtype)
        fade_samples = int(round(self.sample_rate * self.packet_fade_ms / 1000.0))
        spans = []
        sorted_packets = sorted(lost_packets)
        span_start = span_end = None
        for packet_index in sorted_packets:
            if span_start is None:
                span_start = span_end = packet_index
            elif packet_index == span_end + 1:
                span_end = packet_index
            else:
                spans.append((span_start, span_end))
                span_start = span_end = packet_index
        if span_start is not None:
            spans.append((span_start, span_end))

        sample_spans = []
        for first_packet, last_packet in spans:
            start = first_packet * packet_samples
            end = min(audio.shape[-1], (last_packet + 1) * packet_samples)
            mask[start:end] = 0
            fade = min(fade_samples, (end - start) // 2)
            if fade > 1:
                mask[start:start + fade] = torch.linspace(1, 0, fade, device=audio.device, dtype=audio.dtype)
                mask[end - fade:end] = torch.linspace(0, 1, fade, device=audio.device, dtype=audio.dtype)
            sample_spans.append([start, end])

        output = audio * mask.unsqueeze(0)
        return output, {
            "packet_duration_ms": self.packet_duration_ms,
            "packet_loss_rate": len(lost_packets) / num_packets,
            "packet_loss_packets": len(lost_packets),
            "packet_loss_spans": sample_spans,
        }
