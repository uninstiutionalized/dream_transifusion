#!/usr/bin/env python3
"""Evaluate the two completed MoT teacher-forced URGENT baselines."""

from __future__ import annotations

import concurrent.futures
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PY = "/hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-train/bin/python"
EVAL_PY = "/hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-eval/bin/python"
REF_ROOT = Path("/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label")
DATA = REF_ROOT / "data/non_blind"
OWSM = ROOT / "evaluation/espnet/owsm_v3.1_ebf"
RAWNET = ROOT / "evaluation/espnet/voxcelebs12_rawnet3"

RUNS = {
    "gaussian": ROOT / "runs/eval_urgent2026_mot_gaussian_teacher_forced_s8",
    "bridge": ROOT / "runs/eval_urgent2026_mot_bridge_teacher_forced_s8",
}


def env_for(gpu: int, *, threads: int = 1) -> dict[str, str]:
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)})
    return env


def run_logged(cmd: list[str], log: Path, env: dict[str, str]) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def prepare_scps(run: Path) -> tuple[Path, Path, Path]:
    ev = run / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    enhanced = ev / "enhanced.scp"
    reference = ev / "reference_clean.scp"
    with (DATA / "wav.scp").open(encoding="utf-8") as src, enhanced.open("w", encoding="utf-8") as out:
        for line in src:
            if line.strip():
                uid = line.split(maxsplit=1)[0]
                out.write(f"{uid} {run / 'wav' / (uid + '.wav')}\n")
    with (DATA / "spk1.scp").open(encoding="utf-8") as src, reference.open("w", encoding="utf-8") as out:
        for line in src:
            if line.strip():
                uid, rel = line.split(maxsplit=1)
                out.write(f"{uid} {REF_ROOT / rel.strip()}\n")
    return ev, enhanced, reference


def quality(kind: str, gpu: int) -> None:
    run = RUNS[kind]
    ev = run / "eval"
    env = env_for(gpu)
    if not (ev / "_dnsmos.json").is_file():
        code = (
            "from evaluation.dnsmos import calculate_dnsmos_score; "
            f"print(calculate_dnsmos_score({str(run / 'wav')!r}, "
            f"csv_path={str(ev / '_dnsmos.csv')!r}, json_path={str(ev / '_dnsmos.json')!r}))"
        )
        run_logged([TRAIN_PY, "-c", code], ev / "teacher_forced_dnsmos.log", env)
    if not (ev / "_nisqa.json").is_file():
        run_logged(
            [TRAIN_PY, "-m", "evaluation.nisqa", "-t", str(run / "wav"), "--device", "cuda", "--batch-size", "16", "--output-dir", str(ev)],
            ev / "teacher_forced_nisqa.log", env,
        )
    if not (ev / "_utmos.json").is_file():
        run_logged(
            [TRAIN_PY, "-m", "evaluation.utmos", "-t", str(run / "wav"), "--device", "cuda", "--output-dir", str(ev), "--cache-dir", str(ROOT / "evaluation/UTMOS_CACHE")],
            ev / "teacher_forced_utmos.log", env,
        )


def rawnet(kind: str, gpu: int) -> None:
    run = RUNS[kind]
    ev, enhanced, reference = prepare_scps(run)
    target = ev / "urgent2026_spksim.json"
    if target.is_file() and target.stat().st_size:
        return
    run_logged(
        [EVAL_PY, "-m", "evaluation.urgent2026_spksim", "--ref-scp", str(reference), "--enhanced-scp", str(enhanced), "--model-tag", str(RAWNET), "--device", "cuda", "--output-dir", str(ev)],
        ev / "teacher_forced_rawnet3.log", env_for(gpu),
    )


def wavlm(kind: str, gpu: int) -> None:
    run = RUNS[kind]
    ev, enhanced, reference = prepare_scps(run)
    target = ev / "wavlm_large_sim.json"
    if target.is_file() and target.stat().st_size:
        return
    run_logged(
        ["bash", str(ROOT / "evaluation/speaker_sim_wavlm.sh"), "--ref-scp", str(reference), "--ref-root", str(REF_ROOT), "--enhanced-scp", str(enhanced), "--output-dir", str(ev), "--gpu", str(gpu)],
        ev / "teacher_forced_wavlm.log", os.environ.copy(),
    )


def asr(kind: str, gpu: int) -> None:
    run = RUNS[kind]
    ev, enhanced, _ = prepare_scps(run)
    asrd = ev / "urgent2026"
    asrd.mkdir(parents=True, exist_ok=True)
    metrics = asrd / "urgent2026_metrics.json"
    if metrics.is_file() and metrics.stat().st_size:
        return
    shutil.copyfile(DATA / "text", asrd / "text")
    shutil.copyfile(DATA / "utt2lang", asrd / "utt2lang")
    run_logged(
        [EVAL_PY, "-m", "evaluation.urgent2026", "run", "--enhanced-scp", str(enhanced), "--text", str(asrd / "text"), "--utt2lang", str(asrd / "utt2lang"), "--device", "cuda", "--model-tag", str(OWSM), "--cache", str(asrd / "transcripts.jsonl"), "--output-dir", str(asrd), "--resume"],
        asrd / "teacher_forced_owsm.log", env_for(gpu, threads=2),
    )


def main() -> None:
    jobs = [
        ("quality_gaussian", lambda: quality("gaussian", 0)),
        ("quality_bridge", lambda: quality("bridge", 1)),
        ("rawnet_gaussian", lambda: rawnet("gaussian", 2)),
        ("rawnet_bridge", lambda: rawnet("bridge", 3)),
        ("wavlm_gaussian", lambda: wavlm("gaussian", 4)),
        ("wavlm_bridge", lambda: wavlm("bridge", 5)),
        ("asr_gaussian", lambda: asr("gaussian", 6)),
        ("asr_bridge", lambda: asr("bridge", 7)),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {pool.submit(fn): name for name, fn in jobs}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                future.result()
            except Exception as exc:
                print(f"FAILED {name}: {exc!r}", flush=True)
            else:
                print(f"DONE {name}", flush=True)


if __name__ == "__main__":
    main()
