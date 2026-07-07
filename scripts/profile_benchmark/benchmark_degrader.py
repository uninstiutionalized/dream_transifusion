#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from online_degrade_pairs.audio_degrader import AudioDegrader
from online_degrade_pairs.pair_collator import create_pair_dataloader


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Dream-GSR online degradation DataLoader throughput.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "train_local.yaml"))
    parser.add_argument("--batches", type=int, default=100, help="Measured batches after warmup.")
    parser.add_argument("--warmup-batches", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--sample-rate", type=int, default=None)
    parser.add_argument("--keep-last-batch", action="store_true")
    parser.add_argument("--no-prompt", action="store_true", help="Disable prompt sampling during the benchmark.")
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--refresh-filelist-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config_path = Path(args.config).expanduser()
    config = load_config(config_path)

    sample_rate = int(args.sample_rate or config.get("sample_rate", 48000))
    seconds = float(args.seconds or config.get("seconds", 3.0))
    sample_size = int(round(sample_rate * seconds))
    batch_size = int(args.batch_size or config.get("batch_size", 1))
    num_workers = int(args.num_workers if args.num_workers is not None else config.get("num_workers", 0))

    cache_dir = config.get("filelist_cache_dir")
    if cache_dir:
        os.environ["DREAM_GSR_FILELIST_CACHE_DIR"] = str(Path(cache_dir).expanduser())
    if args.refresh_filelist_cache or bool(config.get("refresh_filelist_cache", False)):
        os.environ["DREAM_GSR_REFRESH_FILELIST_CACHE"] = "1"

    degrader = AudioDegrader(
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

    print("Dream-GSR degrader benchmark")
    print(f"  config: {config_path}")
    print(f"  sample_rate: {sample_rate} Hz | seconds: {seconds:g} | sample_size: {sample_size}")
    print(f"  batch_size: {batch_size} | num_workers: {num_workers} | prompt: {bool(prompt_library)}")
    print(f"  noise_files: {len(degrader.noise_files):,} | rir_files: {len(degrader.rir_files):,}")

    build_start = time.perf_counter()
    dataloader = create_pair_dataloader(
        audio_paths=as_paths(config.get("clean_audio")),
        sample_rate=sample_rate,
        sample_size=sample_size,
        batch_size=batch_size,
        degrader=degrader,
        audio_channels=int(config.get("audio_channels", 1)),
        random_crop=not bool(config.get("no_random_crop", False)),
        normalize=not bool(config.get("no_normalize", False)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=not args.no_pin_memory,
        drop_last=not args.keep_last_batch,
        prompt_library=prompt_library,
        prompt_dropout=float(config.get("prompt_dropout", 0.1)),
        prompt_generic_prob=float(config.get("prompt_generic_prob", 0.1)),
        prompt_alt_prob=float(config.get("prompt_alt_prob", 0.25)),
        prompt_professional_prob=float(config.get("prompt_professional_prob", 0.2)),
        prompt_scene_prob=float(config.get("prompt_scene_prob", 0.7)),
    )
    build_elapsed = time.perf_counter() - build_start
    print(f"  dataset_items: {len(dataloader.dataset):,} | batches_per_epoch: {len(dataloader):,}")
    print(f"  dataloader_build_sec: {build_elapsed:.3f}")

    total_target = args.warmup_batches + args.batches
    if len(dataloader) == 0:
        raise SystemExit("Dataloader is empty.")

    batch_times: list[float] = []
    measured_samples = 0
    applied_counts: Counter[str] = Counter()

    iterator = iter(dataloader)
    previous = time.perf_counter()
    measured_start = None

    for batch_idx in range(total_target):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            batch = next(iterator)

        now = time.perf_counter()
        elapsed = now - previous
        previous = now

        if batch_idx >= args.warmup_batches:
            if measured_start is None:
                measured_start = now - elapsed
            batch_times.append(elapsed)
            measured_samples += int(batch["clean"].shape[0])
            for info in batch.get("degrade_info", []):
                applied_counts.update(info.get("applied", []))

    measured_elapsed = sum(batch_times)
    audio_seconds = measured_samples * seconds
    batches_per_sec = len(batch_times) / measured_elapsed if measured_elapsed > 0 else 0.0
    samples_per_sec = measured_samples / measured_elapsed if measured_elapsed > 0 else 0.0
    audio_seconds_per_sec = audio_seconds / measured_elapsed if measured_elapsed > 0 else 0.0

    print("\nResults")
    print(f"  measured_batches: {len(batch_times):,} | measured_samples: {measured_samples:,}")
    print(f"  measured_wall_sec: {measured_elapsed:.3f}")
    print(f"  batch_latency_ms: mean={mean(batch_times) * 1000:.2f} median={median(batch_times) * 1000:.2f}")
    print(f"  throughput: {batches_per_sec:.2f} batches/s | {samples_per_sec:.2f} samples/s")
    print(f"  audio_realtime_factor: {audio_seconds_per_sec:.2f}x")
    if applied_counts:
        print("  applied_degradations:")
        for name, count in applied_counts.most_common():
            print(f"    {name}: {count:,}")


if __name__ == "__main__":
    main()
