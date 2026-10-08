#!/usr/bin/env python3
"""Keep the four-GPU MoT URGENT sweep moving from Gaussian to Bridge."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-train/bin/python"
RUN = ROOT / "runs/train_s3_mot_qwen3_06b_bridge_24k_stage2"
CKPT = RUN / "checkpoint_step_00075000.pt"


def launch_bridge() -> list[subprocess.Popen]:
    children: list[subprocess.Popen] = []
    for gpu, steps in zip(range(4), (1, 2, 4, 8)):
        out = ROOT / f"runs/eval_urgent2026_mot_bridge_s{steps}"
        (out / "logs").mkdir(parents=True, exist_ok=True)
        log = (out / "logs/infer.log").open("a", encoding="utf-8")
        env = os.environ.copy()
        env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        cmd = [
            PYTHON, str(ROOT / "scripts/infer_mot_urgent2026.py"),
            "--run-dir", str(RUN), "--checkpoint", str(CKPT),
            "--output-dir", str(out), "--steps", str(steps),
            "--device", "cuda:0", "--overwrite",
        ]
        print("launch", " ".join(cmd), flush=True)
        children.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
    return children


def main() -> None:
    gaussian = [ROOT / f"runs/eval_urgent2026_mot_gaussian_s{s}/inference_meta.json" for s in (1, 2, 4, 8)]
    print("watching Gaussian completion", flush=True)
    while not all(p.is_file() for p in gaussian):
        time.sleep(60)
    print("Gaussian complete; launching Bridge 1/2/4/8 on GPU0-3", flush=True)
    children = launch_bridge()
    while children:
        alive = []
        for child in children:
            code = child.poll()
            if code is None:
                alive.append(child)
            else:
                print(f"bridge child pid={child.pid} exited code={code}", flush=True)
        children = alive
        if children:
            time.sleep(60)
    print("Bridge sweep complete", flush=True)


if __name__ == "__main__":
    main()
