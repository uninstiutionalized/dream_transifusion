#!/usr/bin/env python3
"""Run local OWSM URGENT-2026 WER/CER/CAcc evaluation for the MoT sweep."""

from __future__ import annotations

import concurrent.futures
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-eval/bin/python"
REF_ROOT = Path("/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label")
DATA = REF_ROOT / "data/non_blind"
MODEL = ROOT / "evaluation/espnet/owsm_v3.1_ebf"


def prepare(d: Path) -> Path:
    ev = d / "eval" / "urgent2026"
    ev.mkdir(parents=True, exist_ok=True)
    enhanced = ev / "enhanced.scp"
    with (DATA / "wav.scp").open(encoding="utf-8") as src, enhanced.open("w", encoding="utf-8") as out:
        for line in src:
            if line.strip():
                uid = line.split(maxsplit=1)[0]
                out.write(f"{uid} {d / 'wav' / (uid + '.wav')}\n")
    shutil.copyfile(DATA / "text", ev / "text")
    shutil.copyfile(DATA / "utt2lang", ev / "utt2lang")
    return ev


def one(item: tuple[int, Path]) -> tuple[str, int, str]:
    gpu, d = item
    ev = prepare(d)
    metrics = ev / "urgent2026_metrics.json"
    if metrics.is_file() and metrics.stat().st_size:
        return str(d), 0, "skip"
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    cmd = [
        PYTHON,
        "-m",
        "evaluation.urgent2026",
        "run",
        "--enhanced-scp",
        str(ev / "enhanced.scp"),
        "--text",
        str(ev / "text"),
        "--utt2lang",
        str(ev / "utt2lang"),
        "--device",
        "cuda",
        "--model-tag",
        str(MODEL),
        "--cache",
        str(ev / "transcripts.jsonl"),
        "--output-dir",
        str(ev),
        "--resume",
    ]
    log = ev / "owsm_local.log"
    with log.open("w", encoding="utf-8") as handle:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    return str(d), p.returncode, "done" if p.returncode == 0 else "failed"


def main() -> None:
    dirs = [ROOT / f"runs/eval_urgent2026_mot_{kind}_s{steps}" for kind in ("gaussian", "bridge") for steps in (1, 2, 4, 8)]
    # Two jobs per A800 keeps all four otherwise-idle GPUs busy while leaving
    # enough memory for two OWSM instances on each device.
    gpu_ids = [int(x) for x in os.environ.get("MOT_ASR_GPUS", "4,5,6,7").split(",") if x.strip()]
    if not gpu_ids:
        raise ValueError("MOT_ASR_GPUS must contain at least one GPU index")
    items = [(gpu_ids[i % len(gpu_ids)], d) for i, d in enumerate(dirs)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(items)) as pool:
        for result in pool.map(one, items):
            print(result, flush=True)


if __name__ == "__main__":
    main()
