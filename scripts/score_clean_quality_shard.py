#!/usr/bin/env python3
"""Fill DNSMOS OVRL, UTMOS and NISQA for one clean-inventory shard.

The input is the JSONL emitted by ``build_clean_quality_shards.py``.  Results
are append-only JSONL and are safe to resume: a row is considered complete
only when all three requested metrics are finite.  DNSMOS is computed only
when the inventory does not already contain an OVRL value; UTMOS and NISQA
are evaluated for every row.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "runs/clean_quality_ge24k_20261016"


def finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def complete(row: dict[str, Any]) -> bool:
    return finite(row.get("dnsmos_ovrl")) and finite(row.get("UTMOS")) and finite(row.get("NISQA_MOS"))


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict) or not row.get("uid") or not row.get("path"):
                raise RuntimeError(f"invalid inventory row at {path}:{line_number}")
            rows.append(row)
    return rows


def read_complete_uids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    done: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("uid") and complete(row):
                done.add(str(row["uid"]))
    return done


def chunks(items: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def make_dnsmos_predictor() -> Any:
    from evaluation.dnsmos import ComputeScore, DEFAULT_DNSMOS_PATH

    primary = os.path.join(DEFAULT_DNSMOS_PATH, "sig_bak_ovr.onnx")
    p808 = os.path.join(DEFAULT_DNSMOS_PATH, "model_v8.onnx")
    return ComputeScore(primary, p808)


def score_dns(row: dict[str, Any], predictor: Any) -> dict[str, float]:
    result = predictor(str(row["path"]), 16000)
    return {
        "dnsmos_ovrl": float(result["OVRL"]),
        "dnsmos_sig": float(result["SIG"]),
        "dnsmos_bak": float(result["BAK"]),
        "p808": float(result["P808_MOS"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--device", default="npu:0", choices=("cpu", "cuda", "npu", "npu:0"))
    parser.add_argument("--nisqa-batch-size", type=int, default=32)
    parser.add_argument("--nisqa-num-workers", type=int, default=4)
    parser.add_argument("--utmos-batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N pending rows (smoke test)")
    parser.add_argument("--flush-every", type=int, default=8)
    args = parser.parse_args()
    if args.shard < 0 or args.shard >= args.num_shards:
        raise SystemExit(f"--shard must be in [0, {args.num_shards})")

    input_root = args.input_root.expanduser().resolve()
    output_root = (args.output_root or input_root / "results").expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    input_path = input_root / "shards" / f"shard_{args.shard:05d}.jsonl"
    output_path = output_root / f"shard_{args.shard:05d}.jsonl"
    error_path = output_root / f"shard_{args.shard:05d}.errors.jsonl"
    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    rows = read_rows(input_path)
    done = read_complete_uids(output_path)
    pending = [row for row in rows if str(row["uid"]) not in done]
    if args.limit > 0:
        pending = pending[: args.limit]
    print(
        f"QUALITY_SHARD_START shard={args.shard} rows={len(rows)} complete={len(done)} pending={len(pending)}",
        flush=True,
    )
    if not pending:
        print("QUALITY_SHARD_DONE no pending rows", flush=True)
        return

    # Load the NPU models once per worker.  DNSMOS stays on CPU ONNX and is
    # only instantiated when this shard has missing prior DNSMOS values.
    from evaluation.utmos import UTMOS22Predictor
    from evaluation.nisqa import NISQAPredictor, NISQA_COLUMNS

    utmos = UTMOS22Predictor(
        device=args.device,
        cache_dir=ROOT / "evaluation/UTMOS_CACHE",
    )
    nisqa = NISQAPredictor(
        repository=ROOT / "evaluation/NISQA",
        model_path=ROOT / "evaluation/NISQA/weights/nisqa.tar",
        device=args.device,
        batch_size=args.nisqa_batch_size,
        num_workers=args.nisqa_num_workers,
    )
    dns = None
    if any(not finite(row.get("dnsmos_ovrl")) for row in pending):
        os.environ.setdefault("DNSMOS_BACKEND", "onnx")
        os.environ.setdefault("DNSMOS_FORCE_CPU", "1")
        os.environ.setdefault("DNSMOS_ORT_INTRA_THREADS", "1")
        os.environ.setdefault("DNSMOS_ORT_INTER_THREADS", "1")
        dns = make_dnsmos_predictor()

    errors = error_path.open("a", encoding="utf-8")
    # Append mode is deliberate: an interrupted task can restart and retain
    # all completed rows.  The uid audit below de-duplicates logically.
    output = output_path.open("a", encoding="utf-8")
    written = 0
    attempted = 0
    started = time.monotonic()
    try:
        for batch_start in range(0, len(pending), args.nisqa_batch_size):
            batch = pending[batch_start : batch_start + args.nisqa_batch_size]
            batch_started = time.monotonic()
            batch_ok: list[dict[str, Any]] = []
            for row in batch:
                uid = str(row["uid"])
                try:
                    if not finite(row.get("dnsmos_ovrl")):
                        row.update(score_dns(row, dns))
                        row["dnsmos_source"] = "computed_clean_quality_shard"
                    batch_ok.append(row)
                except Exception as exc:
                    errors.write(json.dumps({"uid": uid, "path": row.get("path"), "error": repr(exc)}, ensure_ascii=False) + "\n")

            if batch_ok:
                utmos_started = time.monotonic()
                try:
                    utmos_frame = utmos.score_files_batched(
                        [item["path"] for item in batch_ok],
                        batch_size=args.utmos_batch_size,
                    )
                    if len(utmos_frame) != len(batch_ok):
                        raise RuntimeError(f"UTMOS returned {len(utmos_frame)} rows for {len(batch_ok)} files")
                    for item, value in zip(batch_ok, utmos_frame["UTMOS"].tolist()):
                        item["UTMOS"] = float(value)
                except Exception as exc:
                    # The predictor itself retries rejected padded batches;
                    # retain a per-file fallback for an unexpected backend
                    # failure so the shard remains resumable.
                    for row in batch_ok:
                        try:
                            row["UTMOS"] = float(utmos(row["path"]))
                        except Exception as one_exc:
                            errors.write(json.dumps({"uid": row["uid"], "path": row.get("path"), "error": repr(one_exc)}, ensure_ascii=False) + "\n")
                    batch_ok = [row for row in batch_ok if finite(row.get("UTMOS"))]
                print(
                    f"QUALITY_STAGE shard={args.shard} batch={batch_start}:{batch_start + len(batch)} "
                    f"utmos_seconds={time.monotonic() - utmos_started:.1f}", flush=True
                )

            # NISQA's official wrapper accepts a list and performs one padded
            # batch on the NPU.  If a batch has one malformed clip, retry its
            # members individually so a single bad file cannot discard good
            # results from the rest of the shard.
            nisqa_frames: list[pd.Series] = []
            if batch_ok:
                nisqa_started = time.monotonic()
                try:
                    frame = nisqa.score_files([item["path"] for item in batch_ok])
                    if len(frame) != len(batch_ok):
                        raise RuntimeError(f"NISQA returned {len(frame)} rows for {len(batch_ok)} files")
                    nisqa_frames = [frame.iloc[i] for i in range(len(batch_ok))]
                except Exception:
                    nisqa_frames = []
                    for row in batch_ok:
                        try:
                            one = nisqa.score_files([row["path"]])
                            if len(one) != 1:
                                raise RuntimeError(f"NISQA returned {len(one)} rows for one file")
                            nisqa_frames.append(one.iloc[0])
                        except Exception as exc:
                            errors.write(json.dumps({"uid": row["uid"], "path": row.get("path"), "error": repr(exc)}, ensure_ascii=False) + "\n")
                            nisqa_frames.append(None)  # type: ignore[arg-type]
                print(
                    f"QUALITY_STAGE shard={args.shard} batch={batch_start}:{batch_start + len(batch)} "
                    f"nisqa_seconds={time.monotonic() - nisqa_started:.1f}", flush=True
                )

            for row, nisqa_values in zip(batch_ok, nisqa_frames):
                attempted += 1
                if nisqa_values is None:
                    continue
                try:
                    for source_name, output_name in NISQA_COLUMNS.items():
                        row[output_name] = float(nisqa_values[output_name])
                    if not complete(row):
                        raise RuntimeError("non-finite metric returned")
                    output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    written += 1
                except Exception as exc:
                    errors.write(json.dumps({"uid": row["uid"], "path": row.get("path"), "error": repr(exc)}, ensure_ascii=False) + "\n")

            if attempted % max(1, args.flush_every) == 0:
                output.flush()
                errors.flush()
            if attempted == len(batch) or attempted % 100 == 0:
                elapsed = max(time.monotonic() - started, 1e-6)
                print(
                    f"QUALITY_SHARD_PROGRESS shard={args.shard} done={attempted}/{len(pending)} written={written} rate={attempted/elapsed:.2f}/s",
                    flush=True,
                )
    finally:
        output.close()
        errors.close()
    print(f"QUALITY_SHARD_DONE shard={args.shard} written={written} errors={len(pending)-written}", flush=True)


if __name__ == "__main__":
    main()
