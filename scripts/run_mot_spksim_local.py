#!/usr/bin/env python3
"""Run local ESPnet RawNet3 SpkSim for all completed MoT sweeps."""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_PY = "/hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-eval/bin/python"
REF_ROOT = Path("/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label")
DATA = REF_ROOT / "data/non_blind"
MODEL = ROOT / "evaluation/espnet/voxcelebs12_rawnet3"


def prepare(d: Path) -> tuple[Path, Path, Path]:
    ev = d / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    enhanced = ev / "enhanced.scp"
    reference = ev / "reference_clean.scp"
    wav_dir = d / "wav"
    with (DATA / "wav.scp").open(encoding="utf-8") as src, enhanced.open("w", encoding="utf-8") as out:
        for line in src:
            if line.strip():
                uid = line.split(maxsplit=1)[0]
                out.write(f"{uid} {wav_dir / (uid + '.wav')}\n")
    with (DATA / "spk1.scp").open(encoding="utf-8") as src, reference.open("w", encoding="utf-8") as out:
        for line in src:
            if line.strip():
                uid, rel = line.split(maxsplit=1)
                out.write(f"{uid} {REF_ROOT / rel.strip()}\n")
    return ev, enhanced, reference


def one(item: tuple[int, Path]) -> tuple[str, int, str]:
    gpu, d = item
    ev, enhanced, reference = prepare(d)
    target = ev / "urgent2026_spksim.json"
    if target.is_file() and target.stat().st_size:
        return str(d), 0, "skip"
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    cmd = [EVAL_PY, "-m", "evaluation.urgent2026_spksim", "--ref-scp", str(reference),
           "--enhanced-scp", str(enhanced), "--model-tag", str(MODEL), "--device", "cuda",
           "--output-dir", str(ev)]
    log = ev / "rawnet3_local.log"
    with log.open("w", encoding="utf-8") as handle:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    return str(d), p.returncode, "done" if p.returncode == 0 else "failed"


def main() -> None:
    dirs = [ROOT / f"runs/eval_urgent2026_mot_{k}_s{s}" for k in ("gaussian", "bridge") for s in (1, 2, 4, 8)]
    items = [(4 + i % 4, d) for i, d in enumerate(dirs)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for result in pool.map(one, items):
            print(result, flush=True)


if __name__ == "__main__":
    main()
