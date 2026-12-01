#!/usr/bin/env python3
"""Run the official URGENT Track-1 BSRNN-Flow checkpoint.

The upstream script expects an SCP and defaults to CUDA.  This wrapper builds
the SCP from the fixed URGENT nonblind directory and exposes an explicit
CPU/NPU device while leaving the official model and preprocessing untouched.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--seed", type=int, default=None,
                   help="Validation-only deterministic flow noise seed")
    args = p.parse_args()

    if args.seed is not None:
        os.environ["GSE_DETERMINISTIC_NOISE"] = "1"
        os.environ["GSE_NOISE_SEED"] = str(args.seed)

    import sys
    repo = Path(__file__).resolve().parent / "sources" / "urgent2026_challenge_track1"
    sys.path.insert(0, str(repo))
    from baseline_code.inference import main as official_main

    files = sorted(args.input_dir.glob("fileid_*.flac"))
    if args.limit:
        files = files[: args.limit]
    if not 0 <= args.shard_index < args.num_shards:
        p.error('Require 0 <= shard-index < num-shards')
    files = files[args.shard_index::args.num_shards]
    if not files:
        raise SystemExit(f"No fileid_*.flac files in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record = dict(project='dream-gsr', name=args.output_dir.name,
                  config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  sampling_steps=15, prior_complex_power=1.0, batch_size=1,
                  learning_rate=None, warmup_steps=None, cond_drop_prob=None, cfg_strength=None,
                  status='running', started_at=time.time(), expected=len(files))
    record_path = args.output_dir / 'wandb_inference_metrics.json'
    record_path.write_text(json.dumps(record, indent=2)+'\n')
    scp = args.output_dir / "input.scp"
    scp.write_text("".join(f"{f.stem} {f}\n" for f in files))

    class A:
        input_scp = str(scp)
        output_dir = str(args.output_dir)
        ckpt_path = str(args.checkpoint)
        device = args.device

    try:
        official_main(A)
        record.update(status='complete', count=len(list((args.output_dir/'wav').glob('*.wav'))))
    except Exception as exc:
        record.update(status='error', error=repr(exc))
        raise
    finally:
        record['elapsed_seconds'] = time.time()-record['started_at']
        record_path.write_text(json.dumps(record, indent=2)+'\n')


if __name__ == "__main__":
    main()
