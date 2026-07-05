#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys


def run_nvidia_smi(args: list[str]) -> str:
    try:
        return subprocess.check_output(["nvidia-smi", *args], text=True, stderr=subprocess.STDOUT)
    except FileNotFoundError as exc:
        raise SystemExit("nvidia-smi not found; cannot check GPU state") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"nvidia-smi failed:\n{exc.output}") from exc


def parse_visible_devices() -> list[int] | None:
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not value:
        return None
    devices: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if item.isdigit():
            devices.append(int(item))
    return devices or None


def query_gpus() -> list[dict[str, int]]:
    output = run_nvidia_smi([
        "--query-gpu=index,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ])
    rows = []
    for row in csv.reader(output.splitlines()):
        if len(row) != 4:
            continue
        rows.append(
            {
                "index": int(row[0].strip()),
                "total": int(row[1].strip()),
                "used": int(row[2].strip()),
                "free": int(row[3].strip()),
            }
        )
    return rows


def query_compute_processes() -> dict[int, list[dict[str, str]]]:
    output = run_nvidia_smi([
        "--query-compute-apps=gpu_bus_id,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    bus_to_index = {}
    topo = run_nvidia_smi(["--query-gpu=index,pci.bus_id", "--format=csv,noheader"])
    for row in csv.reader(topo.splitlines()):
        if len(row) == 2:
            bus_to_index[row[1].strip()] = int(row[0].strip())

    result: dict[int, list[dict[str, str]]] = {}
    for row in csv.reader(output.splitlines()):
        if len(row) != 4:
            continue
        bus_id = row[0].strip()
        index = bus_to_index.get(bus_id)
        if index is None:
            continue
        result.setdefault(index, []).append(
            {
                "pid": row[1].strip(),
                "name": row[2].strip(),
                "used_memory": row[3].strip(),
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Fail fast when selected GPUs do not have enough free memory.")
    parser.add_argument("--num-processes", type=int, default=1)
    parser.add_argument("--min-free-mb", type=int, default=20000)
    args = parser.parse_args()

    gpus = query_gpus()
    if not gpus:
        raise SystemExit("No GPUs reported by nvidia-smi")

    visible = parse_visible_devices()
    selected = [gpu for gpu in gpus if visible is None or gpu["index"] in visible]
    selected = selected[: args.num_processes]
    if len(selected) < args.num_processes:
        raise SystemExit(
            f"Requested {args.num_processes} process(es), but only {len(selected)} visible GPU(s) are available"
        )

    processes = query_compute_processes()
    bad = [gpu for gpu in selected if gpu["free"] < args.min_free_mb]

    print("[gpu-check] selected GPUs:")
    for gpu in selected:
        print(
            f"[gpu-check] gpu={gpu['index']} total={gpu['total']}MiB "
            f"used={gpu['used']}MiB free={gpu['free']}MiB"
        )
        for proc in processes.get(gpu["index"], []):
            print(
                f"[gpu-check]   pid={proc['pid']} mem={proc['used_memory']}MiB "
                f"name={proc['name']}"
            )

    if bad:
        ids = ", ".join(str(gpu["index"]) for gpu in bad)
        print(
            f"[gpu-check] FAIL: GPU(s) {ids} have less than {args.min_free_mb}MiB free. "
            "Clean stale training processes or choose free GPUs with CUDA_VISIBLE_DEVICES.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    print(f"[gpu-check] OK: all selected GPUs have at least {args.min_free_mb}MiB free")


if __name__ == "__main__":
    main()
