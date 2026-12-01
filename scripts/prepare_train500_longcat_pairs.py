#!/usr/bin/env python3
"""Materialize a deterministic 500-pair CFM diagnostic set from train data.

The source, crop, waveform normalization, degradation policy, and duration
sampling are taken from the selected CFM training snapshot.  The output keeps
the clean waveform for LongCat oracle semantic tokens and the degraded
waveform for the CFM noisy-Mel condition.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import soundfile as sf
import yaml


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items() if k != "padding_mask"}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--stage", type=int, choices=(1, 2), default=2)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="Training source snapshot containing enhance_cfm and online_degrade_pairs",
    )
    args = parser.parse_args()
    if args.count <= 0:
        raise ValueError("--count must be positive")

    cfg = yaml.safe_load(args.config.resolve().read_text())
    if args.source_root is not None:
        source_root = args.source_root.resolve()
        sys.path.insert(0, str(source_root))

    # Imports intentionally happen after source-root insertion so the exact
    # training snapshot, rather than the mutable checkout, supplies the data
    # and sampler implementation.
    from enhance_cfm.batching import FrameSampler
    from enhance_cfm.data import Pairs
    from enhance_joint_cfm.batching import load_duration_tables

    recipe = yaml.safe_load(Path(cfg["data"]["recipe"]).read_text())
    durations = load_duration_tables(cfg["data"]["duration_index"], recipe["clean_sources"])
    sampler = FrameSampler(
        durations,
        [float(spec["weight"]) for spec in recipe["clean_sources"]],
        frame_budget=int(cfg["batch"]["frames_per_rank"]),
        max_samples=int(cfg["batch"]["max_samples"]),
        max_seconds=float(cfg["batch"]["max_seconds"]),
        world_size=1,
        rank=0,
        window_samples=int(cfg["batch"]["window_samples"]),
        seed=int(args.seed),
    )
    pairs = Pairs(cfg, args.stage)

    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    clean_dir = output / "clean"
    noisy_dir = output / "noisy"
    clean_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(int(args.seed) ^ 0x5EEDC0DE)
    # Use the production frame sampler for source/duration weighting, then
    # shuffle the selected tickets so the materialized set is not a contiguous
    # duration-sorted prefix of one sampler window.
    tickets = []
    sampler_iter = iter(sampler)
    while len(tickets) < args.count:
        tickets.extend(next(sampler_iter))
    rng.shuffle(tickets)
    tickets = tickets[: args.count]

    manifest_path = output / "pairs.jsonl"
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for number, ticket in enumerate(tickets, start=1):
            pair = pairs[ticket]
            clean = pair["clean"].detach().cpu().float().squeeze(0).numpy()
            noisy = pair["degraded"].detach().cpu().float().squeeze(0).numpy()
            if clean.ndim != 1 or noisy.ndim != 1 or clean.shape != noisy.shape:
                raise ValueError(f"Unexpected pair shape for fileid_{number}: {clean.shape}, {noisy.shape}")
            clean_path = clean_dir / f"fileid_{number}.flac"
            noisy_path = noisy_dir / f"fileid_{number}.flac"
            # PCM_24 keeps the normalized training waveform sufficiently close
            # for reproducible frontend/token checks while remaining portable.
            sf.write(clean_path, clean.clip(-1.0, 1.0), 24000, subtype="PCM_24")
            sf.write(noisy_path, noisy.clip(-1.0, 1.0), 24000, subtype="PCM_24")
            row = {
                "id": f"fileid_{number}",
                "clean_path": str(clean_path),
                "noisy_path": str(noisy_path),
                "sample_rate": 24000,
                "samples": int(clean.shape[0]),
                "seconds": float(clean.shape[0] / 24000.0),
                "ticket": _jsonable(ticket),
                "metadata": _jsonable(pair["metadata"]),
            }
            manifest.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "count": args.count,
        "stage": args.stage,
        "seed": args.seed,
        "sampling": "production FrameSampler, world_size=1, duration-weighted sources",
        "config": str(args.config.resolve()),
        "source_root": str(args.source_root.resolve()) if args.source_root else None,
        "sample_rate": 24000,
        "max_seconds": float(cfg["batch"]["max_seconds"]),
        "clean_dir": str(clean_dir),
        "noisy_dir": str(noisy_dir),
        "pairs_manifest": str(manifest_path),
    }
    (output / "dataset_meta.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
