#!/usr/bin/env python3
"""Score a train-500 enhancement diagnostic and its clean reference."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enhanced-dir", type=Path, required=True)
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dnsmos-dir", type=Path, required=True)
    parser.add_argument("--nisqa-repo", type=Path, required=True)
    parser.add_argument("--nisqa-weights", type=Path, required=True)
    parser.add_argument("--utmos-cache", type=Path, required=True)
    parser.add_argument("--dns-workers", type=int, default=8)
    parser.add_argument("--nisqa-batch-size", type=int, default=8)
    parser.add_argument("--semantic-source", default="unspecified",
                        help="Actual semantic condition, recorded in W&B")
    parser.add_argument("--clean-summary", type=Path,
                        help="Reuse clean scores for the identical diagnostic set")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    import wandb
    from evaluation.dnsmos import calculate_dnsmos_score
    from evaluation.nisqa import calculate_nisqa_score
    from evaluation.utmos import calculate_utmos_score

    run = wandb.init(
        project="Dream-GSR-CFM",
        name=output.parent.name + "_quality",
        mode=os.environ.get("WANDB_MODE", "offline"),
        dir=str(output / "wandb"),
        config={
            "experiment": output.parent.name,
            "enhanced_dir": str(args.enhanced_dir.resolve()),
            "clean_dir": str(args.clean_dir.resolve()),
            "cfm_steps": 8,
            "cfg_strength": 0.5,
            "semantic_source": args.semantic_source,
            "count": 500,
            "metrics": ["DNSMOS", "UTMOS", "NISQA"],
        },
    )
    summaries = {}
    try:
        for label, directory in (("enhanced", args.enhanced_dir), ("clean", args.clean_dir)):
            if label == "clean" and args.clean_summary is not None:
                summaries[label] = json.loads(args.clean_summary.read_text())["clean"]
                run.log({f"clean/{key}": value for key, value in summaries[label].items()})
                continue
            dns = calculate_dnsmos_score(
                directory,
                dnsmos_path=args.dnsmos_dir,
                csv_path=output / f"{label}_dnsmos.csv",
                json_path=output / f"{label}_dnsmos.json",
                workers=args.dns_workers,
            )
            utmos = calculate_utmos_score(
                directory,
                csv_path=output / f"{label}_utmos.csv",
                json_path=output / f"{label}_utmos.json",
                device="npu",
                cache_dir=args.utmos_cache,
            )
            nisqa = calculate_nisqa_score(
                directory,
                nisqa_path=args.nisqa_repo,
                model_path=args.nisqa_weights,
                csv_path=output / f"{label}_nisqa.csv",
                json_path=output / f"{label}_nisqa.json",
                device="npu",
                batch_size=args.nisqa_batch_size,
                num_workers=0,
            )
            row = {
                "SIG": float(dns["SIG"]),
                "BAK": float(dns["BAK"]),
                "OVRL": float(dns["OVRL"]),
                "P808": float(dns["P808"]),
                "UTMOS": float(utmos["UTMOS"].mean()),
                "NISQA_MOS": float(nisqa["NISQA_MOS"].mean()),
            }
            summaries[label] = row
            run.log({f"{label}/{key}": value for key, value in row.items()})
        (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
        print(json.dumps(summaries, indent=2), flush=True)
    finally:
        run.finish()


if __name__ == "__main__":
    main()
