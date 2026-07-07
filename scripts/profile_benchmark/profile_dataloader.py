#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Sequence

import torch
import torchaudio.functional as AF
import yaml
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from online_degrade_pairs.audio_degrader import AudioDegrader
from online_degrade_pairs.audio_degrader import _next_power_of_two
from online_degrade_pairs.audio_file_dataset import (
    DEFAULT_AUDIO_EXTS,
    AudioFileDataset,
    convert_channels,
    load_audio,
    pad_crop,
)
from online_degrade_pairs.prompt_sampler import DegradationPromptSampler


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return data


def as_paths(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [str(value)]
    return [str(item) for item in value]


class ProfiledAudioFileDataset(AudioFileDataset):
    def _load_audio_profiled(self, path: Path) -> tuple[torch.Tensor, dict[str, Any], dict[str, float]]:
        timings: dict[str, float] = {}

        start = time.perf_counter()
        audio, in_sr = load_audio(path)
        timings["clean_load"] = time.perf_counter() - start

        original_num_samples = int(audio.shape[-1])
        if audio.numel() == 0 or original_num_samples == 0:
            raise RuntimeError(f"Loaded empty audio file: {path}")

        start = time.perf_counter()
        if in_sr != self.sample_rate:
            audio = AF.resample(audio, in_sr, self.sample_rate)
            if audio.numel() == 0 or int(audio.shape[-1]) == 0:
                raise RuntimeError(f"Resampling produced empty audio: {path} ({in_sr} -> {self.sample_rate})")
        timings["clean_resample"] = time.perf_counter() - start

        start = time.perf_counter()
        audio = convert_channels(audio, self.audio_channels)
        if audio.numel() == 0 or int(audio.shape[-1]) == 0:
            raise RuntimeError(f"Channel conversion produced empty audio: {path}")
        timings["clean_channels"] = time.perf_counter() - start

        start = time.perf_counter()
        if self.normalize:
            peak = audio.abs().amax().clamp_min(1e-8)
            audio = audio / peak
        timings["clean_normalize"] = time.perf_counter() - start

        metadata = {
            "original_sample_rate": int(in_sr),
            "target_sample_rate": int(self.sample_rate),
            "resampled": bool(in_sr != self.sample_rate),
            "original_num_samples": original_num_samples,
            "num_samples": int(audio.shape[-1]),
            "duration_seconds": original_num_samples / max(1, int(in_sr)),
        }
        return audio, metadata, timings

    def __getitem__(self, index: int) -> dict[str, Any]:
        item_start = time.perf_counter()
        errors = []
        tried: set[int] = set()
        attempts = 0
        load_timings: dict[str, float] = {}

        for attempt in range(self.max_load_attempts):
            attempts = attempt + 1
            if attempt == 0:
                candidate_index = index % len(self.files)
            else:
                candidate_index = random.randrange(len(self.files))
                for _ in range(8):
                    if candidate_index not in tried:
                        break
                    candidate_index = random.randrange(len(self.files))

            tried.add(candidate_index)
            path = self.files[candidate_index]
            try:
                clean, audio_metadata, load_timings = self._load_audio_profiled(path)
                break
            except Exception as exc:
                errors.append(f"{path}: {exc}")
        else:
            sample_errors = "\n".join(errors[:8])
            raise RuntimeError(
                f"Failed to load a valid audio sample after {self.max_load_attempts} attempts. "
                f"First errors:\n{sample_errors}"
            )

        start = time.perf_counter()
        clean, metadata = pad_crop(
            clean,
            sample_size=self.sample_size,
            sample_rate=self.sample_rate,
            random_crop=self.random_crop,
        )
        load_timings["clean_pad_crop"] = time.perf_counter() - start

        metadata.update(audio_metadata)
        metadata["path"] = str(path)

        load_timings["dataset_total"] = time.perf_counter() - item_start
        load_timings["load_attempts"] = float(attempts)

        return {
            "clean": clean.clamp(-1, 1),
            "metadata": metadata,
            "profile": load_timings,
        }


class ProfiledAudioDegrader(AudioDegrader):
    def _load_random_audio_profiled(
        self,
        files: Sequence[Path],
        target_channels: int,
        prefix: str,
    ) -> tuple[torch.Tensor, Path, dict[str, float], dict[str, Any]]:
        timings: dict[str, float] = {}
        details: dict[str, Any] = {}

        path = random.choice(files)
        details[f"{prefix}_path"] = str(path)

        start = time.perf_counter()
        audio, in_sr = load_audio(path)
        timings[f"{prefix}_load"] = time.perf_counter() - start
        details[f"{prefix}_input_sr"] = int(in_sr)
        details[f"{prefix}_input_samples"] = int(audio.shape[-1])

        start = time.perf_counter()
        if in_sr != self.sample_rate:
            audio = AF.resample(audio, in_sr, self.sample_rate)
        timings[f"{prefix}_resample"] = time.perf_counter() - start
        details[f"{prefix}_resampled"] = bool(in_sr != self.sample_rate)
        details[f"{prefix}_samples"] = int(audio.shape[-1])

        start = time.perf_counter()
        audio = convert_channels(audio, target_channels)
        timings[f"{prefix}_channels"] = time.perf_counter() - start

        return audio, path, timings, details

    def _add_noise_profiled(self, clean: torch.Tensor, snr_db: float):
        timings: dict[str, float] = {}
        details: dict[str, Any] = {}

        noise, noise_path, load_timings, load_details = self._load_random_audio_profiled(
            self.noise_files,
            clean.shape[0],
            "noise",
        )
        timings.update(load_timings)
        details.update(load_details)

        start = time.perf_counter()
        noise = self._fit_length(noise, clean.shape[-1]).to(clean.device)
        timings["noise_fit_length"] = time.perf_counter() - start

        start = time.perf_counter()
        clean_power = clean.pow(2).mean().clamp_min(1e-12)
        noise_power = noise.pow(2).mean().clamp_min(1e-12)
        desired_noise_power = clean_power / (10 ** (snr_db / 10))
        scaled_noise = noise * torch.sqrt(desired_noise_power / noise_power)
        out = clean + scaled_noise
        timings["noise_mix"] = time.perf_counter() - start

        return out, noise_path, timings, details

    def _apply_reverb_profiled(self, clean: torch.Tensor):
        timings: dict[str, float] = {}
        details: dict[str, Any] = {}

        rir, rir_path, load_timings, load_details = self._load_random_audio_profiled(self.rir_files, 1, "rir")
        timings.update(load_timings)
        details.update(load_details)

        start = time.perf_counter()
        rir = rir[0].to(clean.device)
        peak = int(rir.abs().argmax().item()) if rir.numel() else 0
        full_len = clean.shape[-1] + rir.numel() - 1
        fft_len = _next_power_of_two(full_len)
        clean_f = torch.fft.rfft(clean, n=fft_len, dim=-1)
        rir_f = torch.fft.rfft(rir.to(device=clean.device, dtype=clean.dtype), n=fft_len, dim=-1)
        convolved = torch.fft.irfft(clean_f * rir_f.unsqueeze(0), n=fft_len, dim=-1)[..., :full_len]
        out = self._align_length(convolved[..., peak:peak + clean.shape[-1]], clean.shape[-1])
        timings["reverb_conv"] = time.perf_counter() - start
        details["rir_kernel_samples"] = int(rir.numel())
        details["rir_fft_len"] = int(fft_len)

        return out, rir_path, timings, details

    def degrade(self, clean: torch.Tensor, return_info: bool = False):
        if clean.ndim != 2:
            raise ValueError(f"Expected clean audio shaped [channels, samples], got {tuple(clean.shape)}")

        total_start = time.perf_counter()
        timings: dict[str, float] = {}
        details: dict[str, Any] = {}
        degraded = clean.detach().clone().to(torch.float32)
        info: dict[str, object] = {"applied": []}

        if random.random() < self.dynamic_eq_prob:
            start = time.perf_counter()
            degraded, eq_info = self._apply_dynamic_eq(degraded)
            timings["dynamic_eq"] = time.perf_counter() - start
            info["applied"].append("dynamic_eq")
            info["dynamic_eq"] = eq_info

        if self.rir_files and random.random() < self.reverb_prob:
            start = time.perf_counter()
            degraded, rir_path, reverb_timings, reverb_details = self._apply_reverb_profiled(degraded)
            timings["reverb_total"] = time.perf_counter() - start
            timings.update(reverb_timings)
            details.update(reverb_details)
            info["applied"].append("reverb")
            info["rir_path"] = str(rir_path)

        if self.noise_files and random.random() < self.noise_prob:
            snr_db = random.uniform(*self.snr_db_range)
            start = time.perf_counter()
            degraded, noise_path, noise_timings, noise_details = self._add_noise_profiled(degraded, snr_db)
            timings["noise_total"] = time.perf_counter() - start
            timings.update(noise_timings)
            details.update(noise_details)
            info["applied"].append("noise")
            info["noise_path"] = str(noise_path)
            info["snr_db"] = snr_db

        if random.random() < self.clip_prob:
            start = time.perf_counter()
            bound = random.uniform(*self.clip_range)
            degraded = degraded.clamp(-bound, bound)
            timings["clip"] = time.perf_counter() - start
            info["applied"].append("clip")
            info["clip_bound"] = bound

        if self.lowpass_cutoffs and random.random() < self.lowpass_prob:
            start = time.perf_counter()
            cutoff = int(random.choice(self.lowpass_cutoffs))
            cutoff = max(20, min(cutoff, self.sample_rate // 2 - 100))
            degraded = AF.lowpass_biquad(degraded, self.sample_rate, cutoff)
            timings["lowpass"] = time.perf_counter() - start
            info["applied"].append("lowpass")
            info["lowpass_cutoff"] = cutoff

        if self.downsample_rates and random.random() < self.downsample_prob:
            start = time.perf_counter()
            target_rate = int(random.choice(self.downsample_rates))
            target_rate = max(1000, min(target_rate, self.sample_rate))
            original_len = degraded.shape[-1]
            degraded = AF.resample(degraded, self.sample_rate, target_rate)
            degraded = AF.resample(degraded, target_rate, self.sample_rate)
            degraded = self._align_length(degraded, original_len)
            timings["downsample"] = time.perf_counter() - start
            info["applied"].append("downsample")
            info["downsample_rate"] = target_rate
            details["downsample_rate"] = target_rate

        if self.normalize_output:
            start = time.perf_counter()
            peak = degraded.abs().amax().clamp_min(1e-8)
            if peak.item() > 1:
                degraded = degraded / peak
            timings["output_normalize"] = time.perf_counter() - start

        start = time.perf_counter()
        degraded = degraded.clamp(-1, 1)
        timings["output_clamp"] = time.perf_counter() - start

        timings["degrade_total"] = time.perf_counter() - total_start
        info["profile_timings"] = timings
        info["profile_details"] = details
        return (degraded, info) if return_info else degraded


class ProfiledPairCollator:
    def __init__(self, degrader: ProfiledAudioDegrader, prompt_sampler: DegradationPromptSampler | None) -> None:
        self.degrader = degrader
        self.prompt_sampler = prompt_sampler

    def __call__(self, samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
        collate_start = time.perf_counter()
        clean_items = []
        degraded_items = []
        metadata_items = []
        degrade_info_items = []
        prompt_items = []
        prompt_metadata_items = []
        profile_items = []

        for sample in samples:
            clean = sample["clean"]
            degraded, degrade_info = self.degrader(clean, return_info=True)

            prompt_timing = 0.0
            if self.prompt_sampler is not None:
                prompt_start = time.perf_counter()
                prompt_sample = self.prompt_sampler.sample(degrade_info, return_metadata=True)
                prompt_timing = time.perf_counter() - prompt_start
                prompt_items.append(prompt_sample["prompt"])
                prompt_metadata_items.append(prompt_sample)

            profile = dict(sample.get("profile", {}))
            for key, value in degrade_info.get("profile_timings", {}).items():
                profile[key] = float(value)
            profile["prompt_sample"] = prompt_timing
            profile_items.append(profile)

            clean_items.append(clean)
            degraded_items.append(degraded)
            metadata_items.append(sample.get("metadata", {}))
            degrade_info_items.append(degrade_info)

        stack_start = time.perf_counter()
        batch = {
            "clean": torch.stack(clean_items, dim=0),
            "degraded": torch.stack(degraded_items, dim=0),
            "metadata": metadata_items,
            "degrade_info": degrade_info_items,
            "profile": profile_items,
        }
        batch["profile_batch"] = {
            "stack": time.perf_counter() - stack_start,
            "collate_total": time.perf_counter() - collate_start,
        }
        if self.prompt_sampler is not None:
            batch["prompt"] = prompt_items
            batch["prompt_metadata"] = prompt_metadata_items
        return batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile Dream-GSR DataLoader internals: dataset load, online degradation, prompt sampling.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "train_5090_fast.yaml"))
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--warmup-batches", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--no-prompt", action="store_true")
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--refresh-filelist-cache", action="store_true")
    parser.add_argument("--print-slowest", type=int, default=10)
    return parser


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def main() -> None:
    args = build_parser().parse_args()
    config_path = Path(args.config).expanduser()
    config = load_config(config_path)

    sample_rate = int(config.get("sample_rate", 48000))
    seconds = float(args.seconds or config.get("seconds", 3.0))
    sample_size = int(round(sample_rate * seconds))
    batch_size = int(args.batch_size or config.get("batch_size", 1))
    num_workers = int(args.num_workers if args.num_workers is not None else config.get("num_workers", 0))

    cache_dir = config.get("filelist_cache_dir")
    if cache_dir:
        os.environ["DREAM_GSR_FILELIST_CACHE_DIR"] = str(Path(cache_dir).expanduser())
    if args.refresh_filelist_cache or bool(config.get("refresh_filelist_cache", False)):
        os.environ["DREAM_GSR_REFRESH_FILELIST_CACHE"] = "1"

    degrader = ProfiledAudioDegrader(
        sample_rate=sample_rate,
        audio_channels=int(config.get("audio_channels", 1)),
        noise_paths=as_paths(config.get("noise_audio")),
        rir_paths=as_paths(config.get("rir_audio")),
        noise_prob=float(config.get("noise_prob", 0.9)),
        reverb_prob=float(config.get("reverb_prob", 0.5)),
        clip_prob=float(config.get("clip_prob", 0.5)),
        lowpass_prob=float(config.get("lowpass_prob", 0.25)),
        downsample_prob=float(config.get("downsample_prob", 0.25)),
        dynamic_eq_prob=float(config.get("dynamic_eq_prob", 0.5)),
        snr_db_range=(float(config.get("snr_min", -5.0)), float(config.get("snr_max", 20.0))),
        clip_range=(float(config.get("clip_min", 0.06)), float(config.get("clip_max", 0.9))),
    )
    prompt_library = None if args.no_prompt or config.get("no_text_prompt", False) else config.get("prompt_library")
    prompt_sampler = (
        DegradationPromptSampler(
            library_path=prompt_library,
            prompt_dropout=float(config.get("prompt_dropout", 0.1)),
            generic_prob=float(config.get("prompt_generic_prob", 0.1)),
            alt_prompt_prob=float(config.get("prompt_alt_prob", 0.25)),
            professional_prompt_prob=float(config.get("prompt_professional_prob", 0.2)),
            scene_prompt_prob=float(config.get("prompt_scene_prob", 0.7)),
        )
        if prompt_library is not None
        else None
    )

    print("Dream-GSR DataLoader profile")
    print(f"  config: {config_path}")
    print(f"  batch_size: {batch_size} | num_workers: {num_workers} | seconds: {seconds:g}")
    print(f"  noise_files: {len(degrader.noise_files):,} | rir_files: {len(degrader.rir_files):,}")

    build_start = time.perf_counter()
    dataset = ProfiledAudioFileDataset(
        as_paths(config.get("clean_audio")),
        sample_rate=sample_rate,
        sample_size=sample_size,
        audio_channels=int(config.get("audio_channels", 1)),
        random_crop=not bool(config.get("no_random_crop", False)),
        normalize=not bool(config.get("no_normalize", False)),
        exts=DEFAULT_AUDIO_EXTS,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=not args.no_pin_memory,
        drop_last=not bool(config.get("keep_last_batch", False)),
        collate_fn=ProfiledPairCollator(degrader, prompt_sampler),
    )
    print(
        f"  dataset_items: {len(dataset):,} | batches_per_epoch: {len(dataloader):,} | "
        f"build_sec: {time.perf_counter() - build_start:.3f}"
    )

    measured_fetch: list[float] = []
    sample_timings: dict[str, list[float]] = defaultdict(list)
    batch_timings: dict[str, list[float]] = defaultdict(list)
    applied_counts: Counter[str] = Counter()
    slow_samples: list[tuple[float, dict[str, Any], dict[str, Any]]] = []

    iterator = iter(dataloader)
    total_batches = args.warmup_batches + args.batches
    for batch_idx in range(total_batches):
        start = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            batch = next(iterator)
        fetch_elapsed = time.perf_counter() - start

        measured = batch_idx >= args.warmup_batches
        if not measured:
            print(f"warmup batch {batch_idx + 1}/{args.warmup_batches}: fetch={fetch_elapsed:.3f}s")
            continue

        measured_idx = batch_idx - args.warmup_batches + 1
        measured_fetch.append(fetch_elapsed)
        print(f"batch {measured_idx}/{args.batches}: fetch={fetch_elapsed:.3f}s")

        for key, value in batch.get("profile_batch", {}).items():
            batch_timings[key].append(float(value))

        for profile, metadata, degrade_info in zip(batch["profile"], batch["metadata"], batch["degrade_info"]):
            for key, value in profile.items():
                sample_timings[key].append(float(value))
            applied_counts.update(degrade_info.get("applied", []))
            slow_samples.append((float(profile.get("dataset_total", 0.0)) + float(profile.get("degrade_total", 0.0)), metadata, degrade_info))

    print("\nFetch Summary")
    if measured_fetch:
        print(
            f"fetch_batch count={len(measured_fetch)} mean={mean(measured_fetch):.3f}s "
            f"median={median(measured_fetch):.3f}s p90={percentile(measured_fetch, 90):.3f}s "
            f"max={max(measured_fetch):.3f}s total={sum(measured_fetch):.3f}s"
        )

    print("\nSample Timing Summary")
    for key in sorted(sample_timings):
        values = sample_timings[key]
        if not values:
            continue
        print(
            f"{key:22s} count={len(values):4d} mean={mean(values):8.4f}s "
            f"median={median(values):8.4f}s p90={percentile(values, 90):8.4f}s "
            f"max={max(values):8.4f}s total={sum(values):9.3f}s"
        )

    if batch_timings:
        print("\nBatch Timing Summary")
        for key in sorted(batch_timings):
            values = batch_timings[key]
            print(
                f"{key:22s} count={len(values):4d} mean={mean(values):8.4f}s "
                f"median={median(values):8.4f}s max={max(values):8.4f}s total={sum(values):9.3f}s"
            )

    if applied_counts:
        print("\nApplied Degradations")
        for name, count in applied_counts.most_common():
            print(f"  {name}: {count:,}")

    if args.print_slowest > 0 and slow_samples:
        print("\nSlowest Samples")
        for total, metadata, degrade_info in sorted(slow_samples, key=lambda item: item[0], reverse=True)[:args.print_slowest]:
            details = degrade_info.get("profile_details", {})
            timings = degrade_info.get("profile_timings", {})
            print(
                f"  total={total:.3f}s applied={degrade_info.get('applied', [])} "
                f"path={metadata.get('path')}"
            )
            interesting = {
                key: details[key]
                for key in (
                    "noise_path",
                    "noise_input_sr",
                    "noise_input_samples",
                    "rir_path",
                    "rir_input_sr",
                    "rir_input_samples",
                    "rir_kernel_samples",
                    "downsample_rate",
                )
                if key in details
            }
            if interesting:
                print(f"    details={interesting}")
            top_timings = sorted(timings.items(), key=lambda item: float(item[1]), reverse=True)[:6]
            print(f"    top_timings={[(key, round(float(value), 4)) for key, value in top_timings]}")


if __name__ == "__main__":
    main()
