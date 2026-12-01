#!/usr/bin/env python3
"""Run the 500-pair training-data LongCat-GT CFM diagnostic with W&B."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--stage", type=int, choices=(1, 2), default=2)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--workers", type=int, choices=(1, 4, 8), default=4)
    args = parser.parse_args()

    training_dir = args.training_dir.resolve()
    checkpoint = args.checkpoint.resolve()
    output = args.output_dir.resolve()
    existing = [path for path in output.iterdir() if path.name != "job.log"] if output.exists() else []
    if existing:
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "dataset"
    inference = output / "inference"
    source_root = training_dir / "source"
    config = training_dir / "resolved_config.yaml"
    for path in (config, checkpoint, source_root):
        if not path.exists():
            raise FileNotFoundError(path)

    import wandb

    run = wandb.init(
        project="Dream-GSR-CFM",
        name=output.name,
        mode=os.environ.get("WANDB_MODE", "offline"),
        dir=str(output / "wandb"),
        config={
            "experiment": output.name,
            "training_dir": str(training_dir),
            "checkpoint": str(checkpoint),
            "count": args.count,
            "degradation_stage": args.stage,
            "seed": args.seed,
            "workers": args.workers,
            "semantic_source": "clean_gt_longcat",
            "cfm_steps": 8,
            "cfg_strength": 0.5,
            "cfg_null_mode": "token_and_noisy",
            "chunk_seconds": 10.0,
            "overlap_seconds": 1.0,
        },
    )
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("WANDB_MODE", "offline")
    try:
        prep = [
            sys.executable,
            str(ROOT / "scripts/prepare_train500_longcat_pairs.py"),
            "--config", str(config),
            "--source-root", str(source_root),
            "--output-dir", str(dataset),
            "--count", str(args.count),
            "--stage", str(args.stage),
            "--seed", str(args.seed),
        ]
        with (output / "prepare.log").open("w", encoding="utf-8") as log:
            subprocess.run(prep, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        dataset_meta = json.loads((dataset / "dataset_meta.json").read_text())
        run.log({"dataset/count": dataset_meta["count"], "dataset/stage": dataset_meta["stage"]}, step=0)

        infer = [
            sys.executable,
            str(ROOT / "scripts/infer_longcat_cfm.py"),
            "--training-dir", str(training_dir),
            "--checkpoint", str(checkpoint),
            "--input-dir", str(dataset / "noisy"),
            "--semantic-input-dir", str(dataset / "clean"),
            "--output-dir", str(inference),
            "--workers", str(args.workers),
            "--expected-count", str(args.count),
            "--preserve-input-amplitude",
        ]
        with (output / "inference.log").open("w", encoding="utf-8") as log:
            subprocess.run(infer, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        meta = json.loads((inference / "inference_meta.json").read_text())
        run.log({
            "inference/processed": int(meta.get("processed", 0)),
            "inference/failed": int(meta.get("failed", 0)),
            "inference/semantic_source_clean_gt": 1,
        }, step=1)
        print(json.dumps({"dataset": dataset_meta, "inference": meta}, ensure_ascii=False, indent=2))
    finally:
        run.finish()


if __name__ == "__main__":
    main()
