#!/usr/bin/env python3
"""Run the repository's DNSMOS/NISQA/UTMOS stack on completed MoT outputs.

The cluster node does not have the historical evaluation Docker images, so this
uses the same checked-in implementations and cached model files directly.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-train/bin/python"
OUT_ROOT = ROOT / "runs"


def complete(d: Path) -> bool:
    p = d / "manifest.jsonl"
    if not p.is_file():
        return False
    return sum(1 for line in p.open(encoding="utf-8") if line.strip()) >= 1023


def run(cmd: list[str], env: dict[str, str]) -> None:
    print("RUN", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main() -> None:
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": "4", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    dirs = [
        OUT_ROOT / f"eval_urgent2026_mot_{kind}_s{steps}"
        for kind in ("gaussian", "bridge")
        for steps in (1, 2, 4, 8)
    ]
    for d in dirs:
        if not complete(d):
            print("WAIT/SKIP incomplete", d, flush=True)
            continue
        wav = d / "wav"
        ev = d / "eval"
        ev.mkdir(parents=True, exist_ok=True)
        if not (ev / "_dnsmos.json").is_file():
            code = (
                "from evaluation.dnsmos import calculate_dnsmos_score; "
                f"print(calculate_dnsmos_score({str(wav)!r}, "
                f"csv_path={str(ev / '_dnsmos.csv')!r}, "
                f"json_path={str(ev / '_dnsmos.json')!r}))"
            )
            run([PYTHON, "-c", code], env)
        if not (ev / "_nisqa.json").is_file():
            run([PYTHON, "-m", "evaluation.nisqa", "-t", str(wav), "--device", "cuda", "--batch-size", "16", "--output-dir", str(ev)], env)
        if not (ev / "_utmos.json").is_file():
            run([PYTHON, "-m", "evaluation.utmos", "-t", str(wav), "--device", "cuda", "--output-dir", str(ev), "--cache-dir", str(ROOT / "evaluation/UTMOS_CACHE")], env)
        print("QUALITY_DONE", d, flush=True)


if __name__ == "__main__":
    main()
