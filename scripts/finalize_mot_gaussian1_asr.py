#!/usr/bin/env python3
"""Wait for Gaussian-1 OWSM transcription and write the official score files."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AR = ROOT / "runs/eval_urgent2026_mot_gaussian_s1/eval/urgent2026"
PYTHON = "/hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-eval/bin/python"


def main() -> None:
    cache = AR / "transcripts.jsonl"
    while True:
        count = sum(1 for line in cache.open(encoding="utf-8") if line.strip()) if cache.is_file() else 0
        print(f"transcripts={count}/1023", flush=True)
        if count >= 1023:
            break
        time.sleep(30)
    out = AR / "score"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([PYTHON, "-m", "evaluation.urgent2026", "score", "--cache", str(cache), "--output-dir", str(out)], cwd=ROOT, check=True)
    print((out / "urgent2026_metrics.json").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
