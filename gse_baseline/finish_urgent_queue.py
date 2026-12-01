#!/usr/bin/env python3
"""Wait for complete inference, then run the existing URGENT scorers locally.

Start one quality worker in the quality image and one ASR worker in the
ESPnet image. Both may expose the same NPU: persisted dependencies serialize
quality -> ASR for every model. Docker detached workers survive shell exit.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from watch_urgent_single_eval import collect, read, save


def state_path(model, phase):
    return Path(model["output"]) / f"{phase}_queue_state.json"


def complete(model, phase):
    path = state_path(model, phase)
    if not path.exists():
        return False
    value = read(path)
    if value.get("status") == "error":
        raise RuntimeError(f"Dependent evaluation failed: {path}: {value.get('error')}")
    return value.get("status") == "complete"


def inference_ready(model, expected):
    audio = Path(model["audio_dir"])
    actual = {p.stem for p in audio.glob("fileid_*.wav")}
    if actual - expected:
        raise ValueError(f"Unexpected output IDs: {sorted(actual - expected)}")
    if actual != expected:
        return False
    # End markers are emitted only after sf.write has closed the final file.
    if model.get("completion_record"):
        try:
            record = read(model["completion_record"])
        except json.JSONDecodeError:
            return False
        if record.get("status") == "error":
            raise RuntimeError(f"Inference failed: {record.get('error')}")
        return record.get("status") == "complete"
    for item in model["completion_logs"]:
        path = Path(item["path"])
        if not path.exists() or item["marker"] not in path.read_text(errors="replace"):
            return False
    return True


def validate_audio(model, expected):
    import numpy as np
    import soundfile as sf
    seconds = 0.0
    for uid in sorted(expected):
        path = Path(model["audio_dir"]) / f"{uid}.wav"
        audio, sr = sf.read(path)
        if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"Invalid enhanced audio: {path}")
        seconds += len(audio) / sr
    return {"count": len(expected), "seconds": seconds, "finite": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--phase", choices=("quality", "asr"), required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    expected = {p.stem for p in Path(plan["input"]).glob("fileid_*.flac")}
    if len(expected) != 1023:
        raise ValueError(f"Expected 1023 URGENT inputs, got {len(expected)}")
    phase = args.phase
    previous = None
    os.chdir(ROOT)
    for model in plan["models"]:
        output = Path(model["output"])
        output.mkdir(parents=True, exist_ok=True)
        lock = (output / f"{phase}_queue.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if complete(model, phase):
            print(f"Already complete: {model['name']} {phase}", flush=True)
            previous = model
            lock.close()
            continue
        state = dict(status="waiting", phase=phase, model=model["name"],
                     started_at=time.time(), parent_containers=model["inference_containers"],
                     container=os.environ.get("HOSTNAME"), image=plan[phase + "_image"],
                     physical_npu=plan["physical_npu"], npu_count=1)
        path = state_path(model, phase)
        save(path, state)
        print(f"Waiting: {model['name']} {phase}", flush=True)
        try:
            while True:
                if phase == "quality":
                    ready = (previous is None or complete(previous, "asr")) and inference_ready(model, expected)
                else:
                    ready = complete(model, "quality")
                if ready:
                    break
                time.sleep(30)
            if phase == "quality":
                state["audio_validation"] = validate_audio(model, expected)
            script = ("run_urgent_quality_single_npu.sh" if phase == "quality"
                      else "run_urgent_asr_4npu.sh")
            command = ["bash", str(ROOT / "scripts" / script), model["audio_dir"],
                       str(output / "eval_ascend")]
            state.update(status="running", command=command)
            save(path, state)
            print(f"Starting: {model['name']} {phase}", flush=True)
            with (output / f"auto_{phase}.log").open("a") as handle:
                subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
            if phase == "asr":
                result = collect(dict(output=str(output), expected=len(expected),
                                      checkpoint=model["checkpoints"], step=None))
                if result is None:
                    raise RuntimeError("Scorers returned without complete metrics")
                result.update(model=model["name"], input=plan["input"],
                              inference_containers=model["inference_containers"],
                              inference_parameters=model["inference_parameters"])
                save(output / "metrics_summary.json", result)
                save(output / "wandb_evaluation_metrics.json", dict(
                    project="dream-gsr", name=model["name"] + "-urgent2026-eval-20261126",
                    status="complete", config=model, learning_rate=None, warmup_steps=None,
                    cond_drop_prob=None, cfg_strength=None,
                    summary={"eval/" + k: v for k, v in result["scores"].items()}))
                print(json.dumps(result["scores"]), flush=True)
            state.update(status="complete", finished_at=time.time())
            save(path, state)
        except Exception as exc:
            state.update(status="error", error=repr(exc), finished_at=time.time())
            save(path, state)
            raise
        finally:
            lock.close()
        previous = model


if __name__ == "__main__":
    main()
