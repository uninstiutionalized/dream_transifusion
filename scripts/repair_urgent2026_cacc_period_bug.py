#!/usr/bin/env python3
"""Repair legacy OWSM period-token corruption and regenerate CAcc outputs."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from evaluation.urgent2026_asr import CACHE_SCHEMA_VERSION
from evaluation.urgent2026_score import score_transcript_caches


_SPLIT_CACHE_RE = re.compile(r"^transcripts\.(\d+)\.jsonl$")
_CORRUPTED_PERIOD_RE = re.compile(r"/(?:[^\s/]+/)*owsm_v3\.1_ebf")


def _cache_paths(result_dir: Path) -> list[Path]:
    split = []
    for path in result_dir.glob("transcripts.*.jsonl"):
        match = _SPLIT_CACHE_RE.match(path.name)
        if match:
            split.append((int(match.group(1)), path))
    if split:
        return [path for _, path in sorted(split)]
    unsplit = result_dir / "transcripts.jsonl"
    return [unsplit] if unsplit.is_file() else []


def _read_records(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            records.append(record)
    return records


def _expected_ids(result_dir: Path) -> set[str] | None:
    enhanced_scp = result_dir / "enhanced.scp"
    if not enhanced_scp.is_file():
        return None
    ids = set()
    with enhanced_scp.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.strip().split()
            if len(fields) != 2:
                raise ValueError(
                    f"Expected '<utt_id> <audio_path>' at "
                    f"{enhanced_scp}:{line_number}"
                )
            if fields[0] in ids:
                raise ValueError(f"Duplicate utterance ID in {enhanced_scp}: {fields[0]}")
            ids.add(fields[0])
    return ids


def _write_records_atomically(path: Path, records: list[dict[str, Any]]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def repair_result_dir(
    result_dir: Path,
    *,
    expected_utterances: int,
    backup_suffix: str | None,
    dry_run: bool,
) -> dict[str, Any]:
    caches = _cache_paths(result_dir)
    if not caches:
        raise FileNotFoundError(f"No transcript caches found in {result_dir}")

    records_by_cache = [(path, _read_records(path)) for path in caches]
    records = [record for _, shard in records_by_cache for record in shard]
    ids = [str(record.get("utt_id", "")) for record in records]
    if len(records) != expected_utterances:
        raise ValueError(
            f"{result_dir}: expected {expected_utterances} records, got {len(records)}"
        )
    if len(set(ids)) != len(ids):
        raise ValueError(f"{result_dir}: transcript caches contain duplicate IDs")
    expected_ids = _expected_ids(result_dir)
    if expected_ids is not None and set(ids) != expected_ids:
        raise ValueError(
            f"{result_dir}: cache/enhanced.scp ID mismatch "
            f"(missing={len(expected_ids - set(ids))}, extra={len(set(ids) - expected_ids)})"
        )

    replacements = 0
    contaminated_utterances = 0
    for _, shard in records_by_cache:
        for record in shard:
            hypothesis = str(record.get("hypothesis", ""))
            repaired, count = _CORRUPTED_PERIOD_RE.subn(".", hypothesis)
            if count:
                record["hypothesis"] = repaired
                replacements += count
                contaminated_utterances += 1
            record["schema_version"] = CACHE_SCHEMA_VERSION

    old_metrics_path = result_dir / "urgent2026_metrics.json"
    old_metrics = (
        json.loads(old_metrics_path.read_text(encoding="utf-8"))
        if old_metrics_path.is_file()
        else {}
    )
    if not dry_run:
        for path, shard in records_by_cache:
            if backup_suffix:
                backup = path.with_name(path.name + backup_suffix)
                if not backup.exists():
                    shutil.copy2(path, backup)
            _write_records_atomically(path, shard)
        new_metrics = score_transcript_caches(caches, result_dir)
    else:
        new_metrics = {}

    return {
        "result_dir": str(result_dir),
        "num_utterances": len(records),
        "num_caches": len(caches),
        "contaminated_utterances": contaminated_utterances,
        "replaced_period_tokens": replacements,
        "old_CAcc": old_metrics.get("CAcc"),
        "new_CAcc": new_metrics.get("CAcc"),
        "old_CER": old_metrics.get("CER"),
        "new_CER": new_metrics.get("CER"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Repair the legacy local-OWSM '.' token corruption in transcript caches "
            "and regenerate URGENT WER/CER/CAcc result files."
        )
    )
    parser.add_argument("root", type=Path, help="Root containing urgent2026_metrics.json files")
    parser.add_argument("--expected-utterances", type=int, default=1023)
    parser.add_argument(
        "--backup-suffix",
        default=".pre-period-fix.bak",
        help="Backup suffix; pass an empty string to disable backups",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    result_dirs = sorted(
        path.parent for path in root.rglob("urgent2026_metrics.json")
    )
    if not result_dirs:
        raise ValueError(f"No URGENT result directories found under {root}")

    summaries = []
    for index, result_dir in enumerate(result_dirs, start=1):
        summary = repair_result_dir(
            result_dir,
            expected_utterances=args.expected_utterances,
            backup_suffix=args.backup_suffix or None,
            dry_run=args.dry_run,
        )
        summaries.append(summary)
        print(
            f"[{index}/{len(result_dirs)}] {result_dir}: "
            f"utts={summary['contaminated_utterances']} "
            f"periods={summary['replaced_period_tokens']} "
            f"CAcc={summary['old_CAcc']} -> {summary['new_CAcc']}",
            flush=True,
        )

    report = {
        "root": str(root),
        "dry_run": args.dry_run,
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "num_result_dirs": len(summaries),
        "total_contaminated_utterances": sum(
            item["contaminated_utterances"] for item in summaries
        ),
        "total_replaced_period_tokens": sum(
            item["replaced_period_tokens"] for item in summaries
        ),
        "results": summaries,
    }
    report_path = (
        args.report.expanduser().resolve()
        if args.report is not None
        else root / "_urgent2026_cacc_period_repair.json"
    )
    if not args.dry_run:
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({key: report[key] for key in report if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
