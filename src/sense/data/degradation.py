from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torchaudio.functional as AF
from omegaconf import OmegaConf


def _load_mono(path: str | Path, sample_rate: int) -> torch.Tensor:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(audio.T.copy()).mean(0, keepdim=True)
    if sr != sample_rate:
        wav = AF.resample(wav, int(sr), sample_rate)
    return wav


class WeightedAudioPool:
    def __init__(self, entries: list[tuple[list[Path], float]], sample_rate: int):
        self.entries = [(paths, float(weight)) for paths, weight in entries if paths and weight > 0]
        self.sample_rate = sample_rate

    def __bool__(self):
        return bool(self.entries)

    def sample(self) -> tuple[torch.Tensor, Path]:
        paths, _ = random.choices(self.entries, weights=[item[1] for item in self.entries], k=1)[0]
        path = random.choice(paths)
        return _load_mono(path, self.sample_rate), path


def _fit_length(wav: torch.Tensor, length: int) -> torch.Tensor:
    if wav.shape[-1] < length:
        repeats = (length + wav.shape[-1] - 1) // wav.shape[-1]
        wav = wav.repeat(1, repeats)
    if wav.shape[-1] > length:
        start = random.randint(0, wav.shape[-1] - length)
        wav = wav[:, start : start + length]
    return wav


def _align_length(wav: torch.Tensor, length: int) -> torch.Tensor:
    return torch.nn.functional.pad(wav[..., :length], (0, max(0, length - wav.shape[-1])))


@dataclass
class DegradationPlan:
    scenario: str
    difficulty: str
    effects: list[str]


class OnlineDegrader:
    """Dream-GSR-style scene degradation operating on 24 kHz waveforms."""

    def __init__(self, config_path: str | Path, sample_rate: int, noise_pool: WeightedAudioPool, rir_pool: WeightedAudioPool):
        self.config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
        self.sample_rate = int(sample_rate)
        self.noise_pool = noise_pool
        self.rir_pool = rir_pool

    def _plan(self) -> DegradationPlan:
        scenarios = self.config["scenarios"]
        names = list(scenarios)
        scenario = random.choices(names, weights=[scenarios[name]["probability"] for name in names], k=1)[0]
        cfg = scenarios[scenario]
        difficulty = random.choices(list(cfg["difficulty_weights"]), weights=list(cfg["difficulty_weights"].values()), k=1)[0]
        variants = cfg["variants"]
        variant = random.choices(variants, weights=[item["weight"] for item in variants], k=1)[0]
        return DegradationPlan(scenario, difficulty, list(variant.get("effects", [])))

    def _range(self, name: str, difficulty: str) -> tuple[float, float]:
        value: Any = self.config["effect_parameters"][name][difficulty]
        if isinstance(value, list) and value and isinstance(value[0], dict):
            item = random.choices(value, weights=[x.get("weight", 1.0) for x in value], k=1)[0]
            return float(item["min"]), float(item["max"])
        if isinstance(value, dict):
            return float(value["min"]), float(value["max"])
        return float(min(value)), float(max(value))

    def _reverb(self, wav: torch.Tensor) -> tuple[torch.Tensor, str]:
        rir, path = self.rir_pool.sample()
        peak = int(rir[0].abs().argmax())
        n = wav.shape[-1] + rir.shape[-1] - 1
        size = 1 << (n - 1).bit_length()
        wet = torch.fft.irfft(torch.fft.rfft(wav, size) * torch.fft.rfft(rir, size), size)[..., :n]
        wet = wet[..., peak : peak + wav.shape[-1]]
        wet = torch.nn.functional.pad(wet, (0, wav.shape[-1] - wet.shape[-1]))
        wet = wet * wav.square().mean().sqrt() / wet.square().mean().sqrt().clamp_min(1e-8)
        return wet, str(path)

    def _noise(self, wav: torch.Tensor, snr_db: float) -> tuple[torch.Tensor, str]:
        noise, path = self.noise_pool.sample()
        noise = _fit_length(noise, wav.shape[-1])
        def active_power(value):
            active = value.abs() >= value.abs().max().clamp_min(1e-12) * 0.01
            return (value[active].square().mean() if int(active.sum()) >= 32 else value.square().mean()).clamp_min(1e-12)
        scale = torch.sqrt(active_power(wav) / (10 ** (snr_db / 10) * active_power(noise)))
        return wav + noise * scale, str(path)

    def _codec(self, wav: torch.Tensor, profile: str) -> torch.Tensor:
        target = 8_000 if "8k" in profile else 16_000 if "16k" in profile else 24_000
        target = min(target, self.sample_rate)
        output = AF.resample(wav, self.sample_rate, target) if target != self.sample_rate else wav
        output = output.clamp(-1, 1)
        if profile == "mp3_24k":
            container, subtype = "MP3", "MPEG_LAYER_III"
        elif profile == "opus_16k":
            container, subtype = "OGG", "OPUS"
        else:
            container = subtype = None
        if container is not None:
            buffer = io.BytesIO()
            sf.write(buffer, output.cpu().T.numpy(), target, format=container, subtype=subtype)
            buffer.seek(0)
            decoded, _ = sf.read(buffer, dtype="float32", always_2d=True)
            output = torch.from_numpy(decoded.T.copy()).to(wav)
        elif profile.startswith("mulaw"):
            output = AF.mu_law_decoding(AF.mu_law_encoding(output, 256), 256)
        else:
            bits = 6 if "6bit" in profile else 8
            levels = (1 << bits) - 1
            output = torch.round((output + 1) * 0.5 * levels) / levels * 2 - 1
        if target != self.sample_rate:
            output = AF.resample(output, target, self.sample_rate)
        return torch.nn.functional.pad(output[..., : wav.shape[-1]], (0, max(0, wav.shape[-1] - output.shape[-1])))

    def __call__(self, clean: torch.Tensor, return_info: bool = False):
        plan = self._plan()
        wav = clean.detach().clone().float()
        info: dict[str, Any] = {"scenario": plan.scenario, "difficulty": plan.difficulty, "applied": []}
        params = self.config["effect_parameters"]
        for effect in plan.effects:
            if effect == "noise" and self.noise_pool:
                lo, hi = self._range("snr_db", plan.difficulty)
                snr = random.uniform(lo, hi)
                wav, path = self._noise(wav, snr)
                info.update(noise_path=path, snr_db=snr)
            elif effect == "reverb" and self.rir_pool:
                wav, path = self._reverb(wav)
                info["rir_path"] = path
            elif effect == "clip":
                lo, hi = self._range("clip_bound", plan.difficulty)
                bound = random.uniform(lo, hi)
                wav = wav.clamp(-bound, bound)
                info["clip_bound"] = bound
            elif effect in {"lowpass", "microphone"}:
                if effect == "lowpass":
                    choices = params["lowpass_cutoffs"][plan.difficulty]
                    cutoff = min(int(random.choice(choices)), self.sample_rate // 2 - 100)
                    wav = AF.lowpass_biquad(wav, self.sample_rate, cutoff)
                else:
                    highpass = random.choice([60, 100, 150, 250])
                    lowpass = min(random.choice([3500, 5000, 8000, 12000, 16000]), self.sample_rate // 2 - 100)
                    wav = AF.highpass_biquad(wav, self.sample_rate, highpass)
                    wav = AF.lowpass_biquad(wav, self.sample_rate, max(highpass + 100, lowpass))
                    for _ in range(random.randint(1, 2)):
                        center = 10 ** random.uniform(math.log10(100), math.log10(max(200, lowpass)))
                        wav = AF.equalizer_biquad(wav, self.sample_rate, center, random.uniform(-7, 5), random.uniform(0.4, 1.4))
                    drive = random.uniform(1.0, 2.0)
                    saturated = torch.tanh(wav * drive) / math.tanh(drive)
                    wav = wav * 0.75 + saturated * 0.25
            elif effect == "downsample":
                rate = int(random.choice(params["downsample_rates"][plan.difficulty]))
                wav = AF.resample(AF.resample(wav, self.sample_rate, rate), rate, self.sample_rate)[..., : clean.shape[-1]]
            elif effect == "codec":
                profile = str(random.choice(params["codec_profiles"][plan.difficulty]))
                wav = self._codec(wav, profile)
                info["codec_profile"] = profile
            elif effect == "packet_loss":
                packet = params["packet_loss"][plan.difficulty]
                rate = random.uniform(float(packet["min"]), float(packet["max"]))
                frame = max(1, int(0.02 * self.sample_rate))
                packet_count = max(1, math.ceil(wav.shape[-1] / frame))
                target_count = max(1, round(packet_count * rate))
                lost: set[int] = set()
                attempts = 0
                max_burst = int(packet.get("max_burst", 1))
                while len(lost) < target_count and attempts < packet_count * 4:
                    start_packet = random.randrange(packet_count)
                    for packet_index in range(start_packet, min(packet_count, start_packet + random.randint(1, max_burst))):
                        lost.add(packet_index)
                        if len(lost) >= target_count:
                            break
                    attempts += 1
                mask = torch.ones(wav.shape[-1], dtype=wav.dtype, device=wav.device)
                for packet in lost:
                    start, end = packet * frame, min(wav.shape[-1], (packet + 1) * frame)
                    fade = min(int(0.001 * self.sample_rate), (end - start) // 2)
                    mask[start:end] = 0
                    if fade > 1:
                        mask[start : start + fade] = torch.linspace(1, 0, fade, device=wav.device, dtype=wav.dtype)
                        mask[end - fade : end] = torch.linspace(0, 1, fade, device=wav.device, dtype=wav.dtype)
                wav = wav * mask
                info["packet_loss_rate"] = rate
            elif effect == "dynamic_eq":
                bands = []
                for _ in range(random.randint(1, 3)):
                    center = 10 ** random.uniform(math.log10(40), math.log10(min(12000, self.sample_rate / 2 - 100)))
                    gain, q = random.uniform(-5, 5), random.uniform(0.5, 2.0)
                    wav = AF.equalizer_biquad(wav, self.sample_rate, center, gain, q)
                    bands.append({"center": center, "gain": gain, "q": q})
                info["eq_bands"] = bands
            else:
                continue
            info["applied"].append(effect)
        wav = torch.nan_to_num(wav, nan=0.0, posinf=1.0, neginf=-1.0)
        peak = wav.abs().max().clamp_min(1e-8)
        if peak > 1:
            wav = wav / peak
        wav = _align_length(wav, clean.shape[-1]).clamp(-1, 1)
        return (wav, info) if return_info else wav
