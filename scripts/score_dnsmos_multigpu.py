#!/usr/bin/env python3
"""Multi-GPU + multi-thread DNSMOS scoring (no-reference).

Designed for large clean-speech sweeps. Each GPU runs one process with a
bounded ThreadPoolExecutor (default 8; GPU ONNX infer is still serialized by
``ComputeScore._infer_lock``, threads overlap CPU preload).

Examples (inside the Dream-GSR container)::

  # 4 visible GPUs, 8 threads each
  CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/score_dnsmos_multigpu.py \\
    --data-config configs/data/archive/en75_mls25.yaml \\
    --out-dir /tmp/dnsmos_en75 \\
    --gpus 0,1,2,3 \\
    --workers 8

  # Single directory / manifest / path list
  python scripts/score_dnsmos_multigpu.py \\
    --audio-dir /path/to/wavs --out-dir /tmp/dnsmos --gpus 0 --workers 8

  # Resume after interrupt (skips paths already in shard jsonl)
  python scripts/score_dnsmos_multigpu.py ... --resume

From the host, prefer ``scripts/score_dnsmos_multigpu.sh`` (one docker per GPU).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CSV_FIELDS = [
    "source",
    "utt_id",
    "filename",
    "len_in_sec",
    "sr",
    "num_hops",
    "OVRL_raw",
    "SIG_raw",
    "BAK_raw",
    "OVRL",
    "SIG",
    "BAK",
    "P808_MOS",
]


def _parse_gpus(text: str) -> list[str]:
    gpus = [p.strip() for p in text.split(",") if p.strip() != ""]
    if not gpus:
        raise ValueError("--gpus must list at least one device id")
    return gpus


def _load_jobs_from_manifest(manifest_path: Path, source: str | None = None) -> list[dict[str, str]]:
    from online_degrade_pairs.filelist_manifest import load_filelist_manifest

    manifest = load_filelist_manifest(manifest_path)
    name = source or manifest.name
    # Avoid Path.resolve() per file (millions of NFS stats). Manifest roots are
    # already absolute; plain join is enough for scoring.
    root = str(manifest.root)
    jobs: list[dict[str, str]] = []
    for rel in manifest.files:
        abs_path = os.path.normpath(os.path.join(root, rel))
        jobs.append({"source": name, "utt_id": rel, "filename": abs_path})
    return jobs


def _load_jobs_from_data_config(data_config: Path) -> list[dict[str, str]]:
    import yaml

    with data_config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sources = cfg.get("clean_sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"No clean_sources in {data_config}")

    jobs: list[dict[str, str]] = []
    for spec in sources:
        if not isinstance(spec, dict):
            continue
        name = str(spec.get("name") or "unknown")
        source_type = str(spec.get("type", "filelist")).lower()
        if source_type != "filelist":
            raise ValueError(
                f"Unsupported clean source type {source_type!r} for {name}; "
                "only filelist manifests are supported"
            )
        filelist = Path(str(spec["filelist"]))
        if not filelist.is_absolute():
            filelist = REPO_ROOT / filelist
        t0 = time.perf_counter()
        part = _load_jobs_from_manifest(filelist, source=name)
        jobs.extend(part)
        print(
            f"loaded source={name} n={len(part)} in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return jobs


def _load_jobs_from_audio_dir(audio_dir: Path, source: str = "audio_dir") -> list[dict[str, str]]:
    from evaluation._quality_utils import discover_audio_files

    files = discover_audio_files(audio_dir)
    root = audio_dir.expanduser().absolute()
    jobs: list[dict[str, str]] = []
    for path in files:
        abs_path = str(path.absolute())
        try:
            rel = str(Path(abs_path).relative_to(root))
        except ValueError:
            rel = path.name
        jobs.append({"source": source, "utt_id": rel, "filename": abs_path})
    return jobs


def _load_jobs_from_file_list(file_list: Path, source: str = "file_list") -> list[dict[str, str]]:
    jobs: list[dict[str, str]] = []
    with file_list.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            path = Path(line).expanduser()
            if not path.is_absolute():
                abs_path = str((file_list.parent / path).absolute())
            else:
                abs_path = str(path)
            jobs.append(
                {
                    "source": source,
                    "utt_id": os.path.basename(abs_path),
                    "filename": os.path.normpath(abs_path),
                }
            )
    if not jobs:
        raise ValueError(f"No paths in file list: {file_list}")
    return jobs


def collect_jobs(args: argparse.Namespace) -> list[dict[str, str]]:
    modes = [
        args.data_config is not None,
        args.manifest is not None,
        args.audio_dir is not None,
        args.file_list is not None,
    ]
    if sum(bool(m) for m in modes) != 1:
        raise ValueError(
            "Specify exactly one of --data-config / --manifest / --audio-dir / --file-list"
        )
    if args.data_config is not None:
        jobs = _load_jobs_from_data_config(args.data_config.expanduser().resolve())
    elif args.manifest is not None:
        jobs = _load_jobs_from_manifest(args.manifest.expanduser().resolve())
    elif args.audio_dir is not None:
        jobs = _load_jobs_from_audio_dir(args.audio_dir.expanduser().resolve())
    else:
        jobs = _load_jobs_from_file_list(args.file_list.expanduser().resolve())

    if args.limit and args.limit > 0:
        jobs = jobs[: int(args.limit)]
    return jobs


def _shard_slice(n: int, shard_index: int, num_shards: int) -> slice:
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index must be in [0, {num_shards}), got {shard_index}")
    # Contiguous shards keep filesystem locality better than round-robin for MLS trees.
    start = (n * shard_index) // num_shards
    end = (n * (shard_index + 1)) // num_shards
    return slice(start, end)


def _read_done_filenames(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.is_file():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            fn = row.get("filename")
            if isinstance(fn, str):
                done.add(fn)
    return done


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_worker(args: argparse.Namespace) -> None:
    """Score one shard on the single visible GPU (CUDA device 0)."""

    # Cap host BLAS/ORT/torch pools BEFORE importing them. Multi-GPU otherwise
    # spawns ~cpu_count threads per process and livelocks on context switches.
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("DNSMOS_ORT_INTRA_THREADS", "1")
    os.environ.setdefault("DNSMOS_ORT_INTER_THREADS", "1")

    # Import AFTER the launcher has set CUDA_VISIBLE_DEVICES for this process.
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    from evaluation.dnsmos import (
        DEFAULT_DNSMOS_PATH,
        SAMPLING_RATE,
        ComputeScore,
    )

    out_dir = args.out_dir.expanduser().resolve()
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = shard_dir / f"shard{args.shard_index:02d}.jsonl"
    jobs_path = shard_dir / f"shard{args.shard_index:02d}.jobs.jsonl"

    jobs: list[dict[str, str]] = []
    with jobs_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                jobs.append(json.loads(line))

    done = _read_done_filenames(jsonl_path) if args.resume else set()
    pending = [j for j in jobs if j["filename"] not in done]
    print(
        f"[shard {args.shard_index}] gpu={os.environ.get('CUDA_VISIBLE_DEVICES', '?')} "
        f"jobs={len(jobs)} done={len(done)} pending={len(pending)} workers={args.workers}",
        flush=True,
    )
    if not pending:
        print(f"[shard {args.shard_index}] nothing to do", flush=True)
        return

    dnsmos_path = args.dnsmos_path or DEFAULT_DNSMOS_PATH
    primary = os.path.join(dnsmos_path, "sig_bak_ovr.onnx")
    p808 = os.path.join(dnsmos_path, "model_v8.onnx")
    score_fn = ComputeScore(primary, p808)

    def _one(job: dict[str, str]) -> dict[str, Any]:
        raw = score_fn(job["filename"], SAMPLING_RATE)
        return {
            "source": job["source"],
            "utt_id": job["utt_id"],
            "filename": raw["filename"],
            "len_in_sec": float(raw["len_in_sec"]),
            "sr": int(raw["sr"]),
            "num_hops": int(raw["num_hops"]),
            "OVRL_raw": float(raw["OVRL_raw"]),
            "SIG_raw": float(raw["SIG_raw"]),
            "BAK_raw": float(raw["BAK_raw"]),
            "OVRL": float(raw["OVRL"]),
            "SIG": float(raw["SIG"]),
            "BAK": float(raw["BAK"]),
            "P808_MOS": float(raw["P808_MOS"]),
        }

    t0 = time.perf_counter()
    ok = 0
    err = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
        futures = {pool.submit(_one, job): job for job in pending}
        for fut in concurrent.futures.as_completed(futures):
            job = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001 — keep going on bad files
                err += 1
                print(
                    f"[shard {args.shard_index}] FAIL {job['filename']}: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                continue
            _append_jsonl(jsonl_path, row)
            ok += 1
            if ok % 200 == 0 or ok == len(pending):
                elapsed = time.perf_counter() - t0
                rate = ok / elapsed if elapsed > 0 else 0.0
                print(
                    f"[shard {args.shard_index}] {ok}/{len(pending)} "
                    f"({rate:.1f} utt/s, err={err})",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    print(
        f"[shard {args.shard_index}] finished ok={ok} err={err} "
        f"wall={elapsed:.1f}s rate={ok / elapsed if elapsed else 0:.1f} utt/s",
        flush=True,
    )


def write_job_shards(jobs: Sequence[dict[str, str]], out_dir: Path, num_shards: int) -> None:
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    n = len(jobs)
    for i in range(num_shards):
        sl = _shard_slice(n, i, num_shards)
        path = shard_dir / f"shard{i:02d}.jobs.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for job in jobs[sl]:
                f.write(json.dumps(job, ensure_ascii=False) + "\n")
        print(f"wrote {path} n={sl.stop - sl.start}", flush=True)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        rows, key=lambda r: (str(r.get("source", "")), str(r.get("utt_id", "")), str(r["filename"]))
    )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in ordered:
            writer.writerow(row)


def _summary_payload(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    import pandas as pd

    from evaluation.dnsmos import summarize_dnsmos

    frame = pd.DataFrame(list(rows))
    summary = summarize_dnsmos(frame)
    return {
        "num_utterances": len(rows),
        "SIG": summary["SIG"],
        "BAK": summary["BAK"],
        "OVRL": summary["OVRL"],
        "P808": summary["P808"],
    }


def merge_shards(out_dir: Path, num_shards: int) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for i in range(num_shards):
        jsonl_path = out_dir / "shards" / f"shard{i:02d}.jsonl"
        if not jsonl_path.is_file():
            print(f"warn: missing {jsonl_path}", flush=True)
            continue
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

    if not rows:
        raise RuntimeError(f"No scored rows under {out_dir / 'shards'}")

    # Dedup by filename (resume may rewrite; keep last).
    by_fn: dict[str, dict[str, Any]] = {}
    for row in rows:
        by_fn[str(row["filename"])] = row
    uniq = list(by_fn.values())

    # Combined dump (all sources).
    _write_csv(out_dir / "dnsmos_all.csv", uniq)
    all_payload = _summary_payload(uniq)
    (out_dir / "dnsmos_all.json").write_text(
        json.dumps(all_payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"merged all csv={out_dir / 'dnsmos_all.csv'} n={len(uniq)}", flush=True)

    # Per-dataset dumps for downstream training filters.
    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in uniq:
        by_source.setdefault(str(row.get("source") or "unknown"), []).append(row)

    per_source_summaries: dict[str, Any] = {}
    for source, src_rows in sorted(by_source.items()):
        src_dir = out_dir / "by_source" / source
        _write_csv(src_dir / "dnsmos.csv", src_rows)
        # Also keep jsonl for easy line-oriented filtering.
        jsonl_path = src_dir / "dnsmos.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for row in sorted(src_rows, key=lambda r: (str(r.get("utt_id", "")), str(r["filename"]))):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        payload = _summary_payload(src_rows)
        (src_dir / "dnsmos.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        per_source_summaries[source] = payload
        print(f"merged source={source} n={len(src_rows)} -> {src_dir}", flush=True)

    index = {
        "num_utterances": len(uniq),
        "num_sources": len(by_source),
        "all": all_payload,
        "by_source": per_source_summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"summary index -> {out_dir / 'summary.json'}", flush=True)
    return index


def launch_local(args: argparse.Namespace, jobs: Sequence[dict[str, str]]) -> None:
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gpus = _parse_gpus(args.gpus)
    write_job_shards(jobs, out_dir, num_shards=len(gpus))

    meta = {
        "num_jobs": len(jobs),
        "gpus": gpus,
        "workers": int(args.workers),
        "resume": bool(args.resume),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if args.prepare_only:
        print("prepare-only: shard job lists written; not launching workers", flush=True)
        return

    procs: list[tuple[subprocess.Popen, Any, int, str]] = []
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for i, gpu in enumerate(gpus):
        log_path = log_dir / f"shard{i:02d}.gpu{gpu}.log"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--shard-index",
            str(i),
            "--num-shards",
            str(len(gpus)),
            "--out-dir",
            str(out_dir),
            "--workers",
            str(int(args.workers)),
        ]
        if args.dnsmos_path:
            cmd.extend(["--dnsmos-path", str(args.dnsmos_path)])
        if args.resume:
            cmd.append("--resume")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        print(f"launch shard {i} on GPU {gpu} -> {log_path}", flush=True)
        log_f = open(log_path, "w", encoding="utf-8")  # noqa: SIM115 — kept for subprocess lifetime
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        procs.append((proc, log_f, i, gpu))

    failures = 0
    for proc, log_f, i, gpu in procs:
        rc = proc.wait()
        log_f.close()
        print(f"shard {i} gpu={gpu} exit={rc}", flush=True)
        if rc != 0:
            failures += 1

    if failures:
        raise SystemExit(f"{failures}/{len(procs)} shard(s) failed; see {log_dir}")

    merge_shards(out_dir, num_shards=len(gpus))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("inputs (exactly one)")
    src.add_argument("--data-config", type=Path, help="YAML with clean_sources (filelist only)")
    src.add_argument("--manifest", type=Path, help="Single filelist JSON manifest")
    src.add_argument("--audio-dir", type=Path, help="Directory of wav/flac/mp3 (recursive)")
    src.add_argument("--file-list", type=Path, help="Text file with one absolute path per line")

    p.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p.add_argument("--gpus", default="0", help="Comma-separated GPU ids, e.g. 4,5,6,7")
    p.add_argument("--workers", type=int, default=8, help="Threads per GPU (default 8)")
    p.add_argument("--dnsmos-path", type=Path, default=None, help="DNSMOS ONNX directory")
    p.add_argument("--limit", type=int, default=0, help="Optional cap on utterances (smoke test)")
    p.add_argument("--resume", action="store_true", help="Skip filenames already in shard jsonl")
    p.add_argument("--prepare-only", action="store_true", help="Only write shard job lists")
    p.add_argument("--merge-only", action="store_true", help="Only merge existing shard jsonl files")

    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--shard-index", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if int(args.workers) < 1:
        raise SystemExit("--workers must be >= 1")

    out_dir = args.out_dir.expanduser().resolve()

    if args.worker:
        run_worker(args)
        return

    if args.merge_only:
        gpus = _parse_gpus(args.gpus)
        merge_shards(out_dir, num_shards=len(gpus))
        return

    jobs = collect_jobs(args)
    print(f"collected jobs: {len(jobs)}", flush=True)
    launch_local(args, jobs)


if __name__ == "__main__":
    main()
