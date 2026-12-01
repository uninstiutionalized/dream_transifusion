"""Finish registered URGENT baselines using free local NPUs, never VC."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from watch_urgent_single_eval import collect, read, save
from finish_urgent_queue import inference_ready, validate_audio
from summarize_urgent_baselines import summarize


def quality_complete(output, expected):
    directory = output / "eval_ascend"
    for name in ("_dnsmos", "_utmos", "_nisqa"):
        if not (directory / (name + ".json")).exists():
            return False
        with (directory / (name + ".csv")).open() as handle:
            rows = [r for r in csv.DictReader(handle) if r["filename"] != "Average"]
        if len(rows) != len(expected) or {Path(r["filename"]).stem for r in rows} != expected:
            raise ValueError(f"Incomplete metric rows: {directory}/{name}")
        if not all(math.isfinite(float(v)) for r in rows for k, v in r.items() if k != "filename"):
            raise ValueError(f"Nonfinite metric: {directory}/{name}")
    return True


def device_processes():
    result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, check=True)
    if "Process id" not in result.stdout:
        raise RuntimeError("Cannot parse NPU process table; refusing to allocate")
    processes = result.stdout.split("Process id", 1)[1]
    present = {int(m[1]) for m in re.finditer(r"^\|\s*(\d+)\s+910B", result.stdout, re.M)}
    result = {device:set() for device in present}
    for match in re.finditer(r"^\|\s*(\d+)\s+\d+\s*\|\s*(\d+)\s*\|", processes, re.M):
        result[int(match[1])].add(int(match[2]))
    return result


def free_devices(allowed):
    return sorted(d for d, pids in device_processes().items() if d in allowed and not pids)


def available_slots(plan, active):
    occupancy = device_processes()
    reserved = {s["physical_npu"] for s in active}
    available = sorted(d for d,pids in occupancy.items() if d in plan["allowed_devices"] and not pids and d not in reserved)
    # Only an explicitly registered card may co-locate our own scoring jobs.
    # Verify all actual NPU PIDs belong to those containers, including workers.
    for device in plan.get("share_own_eval_devices", []):
        states = [s for s in active if s["physical_npu"] == device]
        if len(states) != 1 or device not in occupancy:
            continue
        top = subprocess.run(["docker", "top", states[0]["container_id"], "-eo", "pid"], capture_output=True, text=True, check=True)
        owned = {int(line.strip()) for line in top.stdout.splitlines() if line.strip().isdigit()}
        if occupancy[device] <= owned:
            available.append(device)
    return available


def launch(plan, model, phase, device):
    output = Path(model["output"])
    name = f"cgy_gse_{model['key']}_{phase}_{int(time.time())}"
    script = "run_urgent_quality_single_npu.sh" if phase == "quality" else "run_urgent_asr_4npu.sh"
    log = output / f"local_{phase}.log"
    inner = "source /usr/local/Ascend/ascend-toolkit/set_env.sh && "
    inner += shlex.join(["bash", str(ROOT / "scripts" / script), model["audio_dir"], str(output / "eval_ascend")])
    inner += " > " + shlex.quote(str(log)) + " 2>&1"
    command = ["docker", "run", "-d", "--name", name, "--runtime=ascend", "--shm-size=16g",
               "-v", plan["home"] + ":" + plan["home"], "-w", str(ROOT)]
    for env in (f"ASCEND_VISIBLE_DEVICES={device}", "ASR_DEVICE_LIST=0", "ASR_BEAM_SIZE=5",
                "OMP_NUM_THREADS=4", "MKL_NUM_THREADS=4", "OPENBLAS_NUM_THREADS=4", "PYTHONUNBUFFERED=1"):
        command += ["-e", env]
    command += [plan[phase + "_image"], "bash", "-lc", inner]
    state = dict(status="launching", command=command, container_name=name, physical_npu=device,
                 phase=phase, parent_containers=model["inference_containers"], started_at=time.time(),
                 node=socket.gethostname(), image=plan[phase + "_image"], log=str(log))
    path = output / f"local_{phase}_state.json"
    save(path, state)
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    state.update(status="running", container_id=result.stdout.strip().splitlines()[-1])
    save(path, state)
    print("LAUNCHED", model["name"], phase, device, state["container_id"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    lock = args.plan.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    expected = {p.stem for p in Path(plan["input"]).glob("fileid_*.flac")}
    if len(expected) != 1023:
        raise ValueError("Expected exactly 1023 input files")
    while True:
        pending, active, finished = [], [], 0
        for model in plan["models"]:
            output = Path(model["output"])
            if not inference_ready(model, expected):
                continue
            validation_path = output / "audio_validation.json"
            if not validation_path.exists():
                save(validation_path, validate_audio(model, expected))
            model_running = False
            for phase in ("asr", "quality"):
                state_path = output / f"local_{phase}_state.json"
                if state_path.exists():
                    state = read(state_path)
                    if state["status"] in ("launching", "error"):
                        raise RuntimeError(f"Inspect ambiguous/failed task: {state_path}")
                    if state["status"] == "running":
                        result = subprocess.run(["docker", "inspect", state["container_id"], "--format", "{{json .State}}"],
                                                capture_output=True, text=True, check=True)
                        container = json.loads(result.stdout)
                        if container["Running"]:
                            active.append(state)
                            model_running = True
                            continue
                        state.update(status="complete" if container["ExitCode"] == 0 else "error",
                                     exit_code=container["ExitCode"], finished_at=time.time())
                        save(state_path, state)
                        if state["status"] == "error":
                            raise RuntimeError(f"Scorer failed: {state_path}")
                done = (quality_complete(output, expected) if phase == "quality" else
                        (output / "eval_ascend/urgent2026/urgent2026_metrics.json").exists())
                if not done:
                    pending.append((model, phase))
            if model_running:
                continue
            result = collect(dict(output=str(output), expected=1023, checkpoint=model["checkpoints"], step=None))
            if result:
                result.update(model=model["name"], input=plan["input"], inference_parameters=model["inference_parameters"])
                save(output / "metrics_summary.json", result)
                save(output / "wandb_evaluation_metrics.json", dict(project="dream-gsr", name=model["key"]+"-urgent2026-local-20261127",
                     config=model, status="complete", summary={"eval/"+k:v for k,v in result["scores"].items()}))
                finished += 1
        summarize()
        if finished == len(plan["models"]):
            print("ALL_LOCAL_EVALUATIONS_COMPLETE", flush=True)
            return
        available = available_slots(plan, active)
        for (model, phase), device in zip(pending, available):
            launch(plan, model, phase, device)
        print("LOCAL_EVAL_PROGRESS", {"complete": finished, "pending": len(pending), "active_devices": [s["physical_npu"] for s in active]}, flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
