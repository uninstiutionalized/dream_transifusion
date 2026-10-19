#!/usr/bin/env python3
"""Scan per-utterance durations for clean sources in a data YAML config.

Writes one JSON index per source under configs/duration_index/ (default):

  {
    "name": "vctk",
    "source_type": "filelist",
    "unit": "seconds",
    "method": "soundfile.info",
    "durations": { "<key>": 3.21, ... },
    ...
  }

For filelist sources, keys are relative paths (same as the manifest).
For hf_parquet (LibriTTS-R), keys are utterance ids from the `id` column.

Example:
  python scripts/scan_utterance_durations.py \\
    --data-config configs/data/archive/en75_mls25.yaml \\
    --workers 32
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from online_degrade_pairs.filelist_manifest import load_filelist_manifest


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _duration_from_path(path: str) -> tuple[str, float | None, str | None]:
    try:
        import soundfile as sf

        info = sf.info(path)
        return path, float(info.frames) / float(info.samplerate), None
    except Exception as exc:  # noqa: BLE001 — collect per-file failures
        return path, None, f"{type(exc).__name__}: {exc}"


def _duration_from_bytes(key: str, raw: bytes) -> tuple[str, float | None, str | None]:
    try:
        import soundfile as sf

        info = sf.info(io.BytesIO(raw))
        return key, float(info.frames) / float(info.samplerate), None
    except Exception as exc:  # noqa: BLE001
        return key, None, f"{type(exc).__name__}: {exc}"


def _histogram(seconds: list[float], edges: list[float]) -> dict[str, int]:
    counts = {f"<{edges[0]}": 0}
    for lo, hi in zip(edges, edges[1:]):
        counts[f"[{lo},{hi})"] = 0
    counts[f">={edges[-1]}"] = 0
    for value in seconds:
        if value < edges[0]:
            counts[f"<{edges[0]}"] += 1
            continue
        placed = False
        for lo, hi in zip(edges, edges[1:]):
            if lo <= value < hi:
                counts[f"[{lo},{hi})"] += 1
                placed = True
                break
        if not placed:
            counts[f">={edges[-1]}"] += 1
    return counts


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    tmp.replace(path)


def _load_yaml_sources(data_config: Path) -> list[dict[str, Any]]:
    with data_config.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    sources = payload.get("clean_sources") or []
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"No clean_sources in {data_config}")
    return sources


def _out_path(out_dir: Path, name: str) -> Path:
    return out_dir / f"{name}.durations.json"


def _is_complete(path: Path, expected_files: int | None = None) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return False
    if payload.get("status") != "ok":
        return False
    durations = payload.get("durations") or {}
    if expected_files is not None and int(payload.get("num_ok", 0)) + int(payload.get("num_failed", 0)) < expected_files:
        # Allow complete-with-failures if we attempted all files.
        if len(durations) + int(payload.get("num_failed", 0)) < expected_files:
            return False
    return True


def scan_filelist_source(
    spec: dict[str, Any],
    *,
    out_path: Path,
    workers: int,
    progress_every: int,
) -> dict[str, Any]:
    filelist = Path(str(spec["filelist"]))
    if not filelist.is_absolute():
        filelist = REPO_ROOT / filelist
    manifest = load_filelist_manifest(filelist)
    name = str(spec.get("name") or manifest.name)
    root = manifest.root
    rel_files = list(manifest.files)
    abs_paths = [str(root / rel) for rel in rel_files]

    print(f"[{name}] filelist scan start | files={len(abs_paths)} workers={workers}", flush=True)
    t0 = time.time()
    durations: dict[str, float] = {}
    failed: list[dict[str, str]] = []

    # Map absolute path -> relative key for results.
    abs_to_rel = {str(root / rel): rel for rel in rel_files}

    done = 0
    chunk = max(workers * 64, 1024)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for start in range(0, len(abs_paths), chunk):
            batch = abs_paths[start : start + chunk]
            futures = [pool.submit(_duration_from_path, path) for path in batch]
            for fut in as_completed(futures):
                abs_path, dur, err = fut.result()
                rel = abs_to_rel.get(abs_path, abs_path)
                if dur is None:
                    failed.append({"key": rel, "error": err or "unknown"})
                else:
                    durations[rel] = round(float(dur), 6)
                done += 1
                if progress_every > 0 and done % progress_every == 0:
                    elapsed = time.time() - t0
                    rate = done / max(elapsed, 1e-6)
                    print(
                        f"[{name}] {done}/{len(abs_paths)} "
                        f"({100.0 * done / len(abs_paths):.1f}%) "
                        f"{rate:.1f} files/s failed={len(failed)}",
                        flush=True,
                    )

    values = list(durations.values())
    total_seconds = float(sum(values)) if values else 0.0
    payload = {
        "name": name,
        "source_type": "filelist",
        "filelist": str(filelist),
        "root": str(root),
        "unit": "seconds",
        "method": "soundfile.info",
        "status": "ok",
        "created_at": _utc_now(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "num_files": len(rel_files),
        "num_ok": len(durations),
        "num_failed": len(failed),
        "total_seconds": round(total_seconds, 3),
        "duration_hours": round(total_seconds / 3600.0, 6),
        "min_seconds": round(min(values), 6) if values else None,
        "max_seconds": round(max(values), 6) if values else None,
        "histogram_sec": _histogram(values, [1, 3, 5, 10, 15, 20, 30, 60]),
        "failed": failed,
        "durations": durations,
        "data_config_weight": spec.get("weight"),
        "data_config_duration_hours": spec.get("duration_hours"),
    }
    _atomic_write_json(out_path, payload)
    print(
        f"[{name}] done -> {out_path} | ok={payload['num_ok']} "
        f"failed={payload['num_failed']} hours={payload['duration_hours']}",
        flush=True,
    )
    return payload


def scan_hf_parquet_source(
    spec: dict[str, Any],
    *,
    out_path: Path,
    workers: int,
    progress_every: int,
) -> dict[str, Any]:
    name = str(spec["name"])
    patterns = [str(p) for p in (spec.get("paths") or [])]
    parquet_files: list[str] = []
    for pattern in patterns:
        parquet_files.extend(sorted(glob.glob(pattern)))
    if not parquet_files:
        raise FileNotFoundError(f"{name}: no parquet matched {patterns}")

    print(
        f"[{name}] parquet scan start | shards={len(parquet_files)} workers={workers}",
        flush=True,
    )
    t0 = time.time()
    durations: dict[str, float] = {}
    failed: list[dict[str, str]] = []
    done = 0

    import pyarrow.parquet as pq

    # Process shard-by-shard to bound memory; parallelize within shard.
    for shard_i, shard in enumerate(parquet_files):
        table = pq.read_table(shard, columns=["id", "audio"])
        ids = table.column("id").to_pylist()
        audios = table.column("audio").to_pylist()
        jobs: list[tuple[str, bytes]] = []
        for utt_id, audio in zip(ids, audios):
            key = str(utt_id)
            if not isinstance(audio, dict) or "bytes" not in audio:
                failed.append({"key": key, "error": "missing audio.bytes"})
                continue
            jobs.append((key, audio["bytes"]))

        # Bound in-flight jobs; audio bytes are already in memory for this shard.
        chunk = max(workers * 32, 512)
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            for start in range(0, len(jobs), chunk):
                batch = jobs[start : start + chunk]
                futures = [pool.submit(_duration_from_bytes, key, raw) for key, raw in batch]
                for fut in as_completed(futures):
                    key, dur, err = fut.result()
                    if dur is None:
                        failed.append({"key": key, "error": err or "unknown"})
                    else:
                        durations[key] = round(float(dur), 6)
                    done += 1
                    if progress_every > 0 and done % progress_every == 0:
                        elapsed = time.time() - t0
                        rate = done / max(elapsed, 1e-6)
                        print(
                            f"[{name}] shard {shard_i + 1}/{len(parquet_files)} "
                            f"rows_done={done} {rate:.1f} utt/s failed={len(failed)}",
                            flush=True,
                        )
        print(
            f"[{name}] finished shard {shard_i + 1}/{len(parquet_files)} "
            f"cumulative_ok={len(durations)}",
            flush=True,
        )

    values = list(durations.values())
    total_seconds = float(sum(values)) if values else 0.0
    payload = {
        "name": name,
        "source_type": "hf_parquet",
        "parquet_paths": patterns,
        "parquet_shards": parquet_files,
        "unit": "seconds",
        "method": "soundfile.info(audio.bytes)",
        "key_field": "id",
        "status": "ok",
        "created_at": _utc_now(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "num_files": len(durations) + len(failed),
        "num_ok": len(durations),
        "num_failed": len(failed),
        "total_seconds": round(total_seconds, 3),
        "duration_hours": round(total_seconds / 3600.0, 6),
        "min_seconds": round(min(values), 6) if values else None,
        "max_seconds": round(max(values), 6) if values else None,
        "histogram_sec": _histogram(values, [1, 3, 5, 10, 15, 20, 30, 60]),
        "failed": failed,
        "durations": durations,
        "data_config_weight": spec.get("weight"),
        "data_config_duration_hours": spec.get("duration_hours"),
    }
    _atomic_write_json(out_path, payload)
    print(
        f"[{name}] done -> {out_path} | ok={payload['num_ok']} "
        f"failed={payload['num_failed']} hours={payload['duration_hours']}",
        flush=True,
    )
    return payload


def _summary_row(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": payload.get("name"),
        "source_type": payload.get("source_type"),
        "num_ok": payload.get("num_ok"),
        "num_failed": payload.get("num_failed"),
        "duration_hours": payload.get("duration_hours"),
        "min_seconds": payload.get("min_seconds"),
        "max_seconds": payload.get("max_seconds"),
        "histogram_sec": payload.get("histogram_sec"),
        "elapsed_seconds": payload.get("elapsed_seconds"),
        "index_file": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-config",
        type=Path,
        default=REPO_ROOT / "configs/data/archive/en75_mls25.yaml",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "configs/duration_index",
    )
    parser.add_argument("--workers", type=int, default=max(8, min(32, (os.cpu_count() or 8))))
    parser.add_argument("--progress-every", type=int, default=5000)
    parser.add_argument("--only", nargs="*", default=None, help="Optional source name filter.")
    parser.add_argument("--force", action="store_true", help="Rescan even if index exists.")
    parser.add_argument("--skip-parquet", action="store_true")
    parser.add_argument("--skip-filelist", action="store_true")
    args = parser.parse_args()

    data_config = args.data_config.expanduser()
    if not data_config.is_absolute():
        data_config = (REPO_ROOT / data_config).resolve()
    out_dir = args.out_dir.expanduser()
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = _load_yaml_sources(data_config)
    if args.only:
        wanted = set(args.only)
        sources = [s for s in sources if str(s.get("name")) in wanted]

    print(
        f"scan_utterance_durations | config={data_config} out={out_dir} "
        f"sources={len(sources)} workers={args.workers}",
        flush=True,
    )

    summary_sources: list[dict[str, Any]] = []
    for spec in sources:
        name = str(spec.get("name") or "unnamed")
        source_type = str(spec.get("type", "filelist")).lower()
        out_path = _out_path(out_dir, name)

        if source_type == "filelist" and args.skip_filelist:
            print(f"[{name}] skip filelist", flush=True)
            continue
        if source_type in {"hf_parquet", "parquet"} and args.skip_parquet:
            print(f"[{name}] skip parquet", flush=True)
            continue

        if not args.force and _is_complete(out_path):
            print(f"[{name}] skip existing {out_path}", flush=True)
            with out_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            row = _summary_row(payload)
            row["index_file"] = str(out_path.relative_to(REPO_ROOT)) if out_path.is_relative_to(REPO_ROOT) else str(out_path)
            summary_sources.append(row)
            continue

        try:
            if source_type == "filelist":
                payload = scan_filelist_source(
                    spec,
                    out_path=out_path,
                    workers=args.workers,
                    progress_every=args.progress_every,
                )
            elif source_type in {"hf_parquet", "parquet"}:
                payload = scan_hf_parquet_source(
                    spec,
                    out_path=out_path,
                    workers=max(1, min(args.workers, 16)),
                    progress_every=args.progress_every,
                )
            else:
                print(f"[{name}] unsupported type={source_type}, skip", flush=True)
                continue
        except Exception as exc:  # noqa: BLE001
            err_payload = {
                "name": name,
                "source_type": source_type,
                "status": "error",
                "created_at": _utc_now(),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            _atomic_write_json(out_path.with_suffix(".error.json"), err_payload)
            print(f"[{name}] ERROR: {exc}", flush=True)
            summary_sources.append(
                {
                    "name": name,
                    "source_type": source_type,
                    "status": "error",
                    "error": str(exc),
                }
            )
            continue

        row = _summary_row(payload)
        row["index_file"] = str(out_path.relative_to(REPO_ROOT)) if out_path.is_relative_to(REPO_ROOT) else str(out_path)
        summary_sources.append(row)

    summary = {
        "data_config": str(data_config.relative_to(REPO_ROOT)) if data_config.is_relative_to(REPO_ROOT) else str(data_config),
        "created_at": _utc_now(),
        "out_dir": str(out_dir.relative_to(REPO_ROOT)) if out_dir.is_relative_to(REPO_ROOT) else str(out_dir),
        "sources": summary_sources,
        "total_ok": sum(int(s.get("num_ok") or 0) for s in summary_sources),
        "total_failed": sum(int(s.get("num_failed") or 0) for s in summary_sources),
        "total_duration_hours": round(
            sum(float(s.get("duration_hours") or 0.0) for s in summary_sources),
            6,
        ),
    }
    summary_path = out_dir / f"{data_config.stem}_summary.json"
    _atomic_write_json(summary_path, summary)
    print(f"wrote summary {summary_path}", flush=True)
    print(
        f"ALL DONE | sources={len(summary_sources)} ok_utt={summary['total_ok']} "
        f"failed_utt={summary['total_failed']} hours={summary['total_duration_hours']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
