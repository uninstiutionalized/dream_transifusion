#!/usr/bin/env python3
"""Compare estimated padding from the actual duration inventory (no audio decoding)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from omegaconf import OmegaConf

from sense.data.duration_batching import DurationBatchSampler, prepare_duration_batches
from sense.data.paper_online import FrameBatchSampler, Inventory


def measure(inventory, sampler, max_seconds):
    valid, padded, samples, batches = 0, 0, 0, 0
    for batch in sampler:
        lengths = [int(min(inventory.duration(index), max_seconds) * 24000 / 256) for index, _, _ in batch]
        valid += sum(lengths)
        padded += max(lengths) * len(lengths)
        samples += len(lengths)
        batches += 1
    return {"valid_frames": valid, "padded_frames": padded, "samples": samples, "batches": batches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="src/sense/configs/SenSE_CFM_Paper_Online.yaml")
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    batch = config["batch"]
    data = json.loads(Path(config["data"]).read_text())
    inventory = Inventory(data["clean"])
    divisor = args.world_size * config["optim"]["accumulation"]
    if batch["global_frames"] % divisor:
        raise ValueError("Global budget must be divisible by world size * accumulation")
    began = time.monotonic()
    index = prepare_duration_batches(
        inventory,
        Path(config["data"]).parent / "duration_batches",
        frame_budget=batch["global_frames"] // divisor,
        max_samples=batch["max_samples"],
        max_seconds=batch["max_seconds"],
    )
    report = {
        "source": "duration metadata; not measured training speed",
        "updates": args.updates,
        "world_size": args.world_size,
        "clean_files": len(inventory),
        "batches_per_epoch": len(index),
        "index": index.descriptor,
        "index_prepare_seconds": time.monotonic() - began,
    }
    for mode in ("random", "duration"):
        totals = {"valid_frames": 0, "padded_frames": 0, "samples": 0, "batches": 0}
        for rank in range(args.world_size):
            kwargs = {
                "seed": config["seed"],
                "rank": rank,
                "world_size": args.world_size,
                "accumulation": config["optim"]["accumulation"],
                "start_update": 0,
                "end_update": args.updates,
            }
            sampler = (
                DurationBatchSampler(index, **kwargs)
                if mode == "duration"
                else FrameBatchSampler(
                    inventory,
                    **kwargs,
                    global_frames=batch["global_frames"],
                    max_samples=batch["max_samples"],
                    max_seconds=batch["max_seconds"],
                )
            )
            values = measure(inventory, sampler, batch["max_seconds"])
            for key, value in values.items():
                totals[key] += value
        totals["padding_fraction"] = 1 - totals["valid_frames"] / totals["padded_frames"]
        totals["padded_per_valid_frame"] = totals["padded_frames"] / totals["valid_frames"]
        report[mode] = totals
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
