#!/usr/bin/env python3
"""Correct audited duration discrepancies after fully decoding every affected MP3.

Original metadata and audio are preserved. Only prepared JSONL metadata,
duration indices, and manifest duration totals are updated. Rerun the audio
audit and configuration generation afterwards to validate the corrections.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf


def write_json(path: Path, value: dict):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def collect_corrections(root: Path, audit: dict):
    prepared = root / "prepared"
    corrections = []
    for language, stats in audit["languages"].items():
        index = json.loads((prepared / "duration_index" / f"emilia_{language.lower()}.durations.json").read_text())
        durations = index["durations"]
        count = 0
        for table_path in sorted((prepared / "audit/archives").glob(f"audio_{language}*.tsv")):
            with table_path.open() as table:
                for line in table:
                    relative, sr, frames, channels = line.rstrip().split("\t")
                    sr, frames, channels = int(sr), int(frames), int(channels)
                    original = durations[relative]
                    actual = frames / sr
                    if abs(actual - original) <= 0.05:
                        continue
                    waveform, decoded_rate = sf.read(root / "audio" / relative, dtype="float32", always_2d=True)
                    if decoded_rate != sr or waveform.shape != (frames, channels) or not np.isfinite(waveform).all():
                        raise ValueError(f"Complete decoding did not match the header: {relative}")
                    corrections.append(
                        {
                            "path": relative,
                            "language": language,
                            "original_duration": original,
                            "duration": actual,
                            "sample_rate": sr,
                            "decoded_frames": frames,
                            "channels": channels,
                            "peak": float(np.abs(waveform).max()),
                        }
                    )
                    count += 1
        if count != stats["duration_mismatches_over_50ms"]:
            raise ValueError(f"Correction inventory differs from the audit for {language}: {count}")
        print(f"DECODED {language}: {count} duration discrepancies", flush=True)
    return corrections


def apply_corrections(root: Path, corrections: list[dict]):
    prepared = root / "prepared"
    summaries = {}
    for language in sorted({item["language"] for item in corrections}):
        selected = {item["path"]: item for item in corrections if item["language"] == language}
        by_id = {Path(path).stem: item for path, item in selected.items()}
        name = f"emilia_{language.lower()}"
        metadata_path = prepared / "metadata" / f"{language}.jsonl"
        temporary = metadata_path.with_suffix(".jsonl.tmp")
        seen = set()
        with metadata_path.open() as source, temporary.open("w") as target:
            for line in source:
                row = json.loads(line)
                if row["id"] in by_id:
                    item = by_id[row["id"]]
                    if row["id"] in seen or Path(row["audio_path"]) != root / "audio" / item["path"]:
                        raise ValueError(f"Duplicate ID or inconsistent audio path: {row['id']}")
                    if not any(
                        math.isclose(float(row["duration"]), item[key], abs_tol=1e-9)
                        for key in ["duration", "original_duration"]
                    ):
                        raise ValueError(f"Unexpected prepared duration for {row['id']}")
                    row["original_duration"] = item["original_duration"]
                    row["duration"] = item["duration"]
                    line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                    seen.add(row["id"])
                target.write(line)
        if seen != set(by_id):
            raise ValueError(f"Missing prepared metadata for {language}")
        temporary.replace(metadata_path)
        index_path = prepared / "duration_index" / f"{name}.durations.json"
        index = json.loads(index_path.read_text())
        for path, item in selected.items():
            if not any(
                math.isclose(index["durations"][path], item[key], abs_tol=1e-9)
                for key in ["duration", "original_duration"]
            ):
                raise ValueError(f"Unexpected index duration for {path}")
            index["durations"][path] = item["duration"]
        index["method"] = "Emilia metadata; discrepancies >50 ms corrected by complete MP3 decoding"
        index["duration_corrections"] = len(selected)
        index["duration_hours"] = sum(index["durations"].values()) / 3600
        write_json(index_path, index)
        manifest_path = prepared / "manifests" / f"{name}.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["duration_hours"] = index["duration_hours"]
        manifest["duration_hours_source"] = index["method"]
        write_json(manifest_path, manifest)
        summaries[language] = {
            "corrected_records": len(selected),
            "duration_change_seconds": sum(item["duration"] - item["original_duration"] for item in selected.values()),
            "prepared_duration_hours": index["duration_hours"],
        }
        print(f"CORRECTED {language}: {len(selected)} metadata/index durations", flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    audit_dir = root / "prepared/audit"
    report_path = audit_dir / "duration_corrections.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["status"] == "ok":
            print("Duration corrections already applied; see duration_corrections.json")
            return
    else:
        audit_path = audit_dir / "audio_audit.json"
        audit = json.loads(audit_path.read_text())
        if audit["failures"] or any(item["missing"] for item in audit["languages"].values()):
            raise RuntimeError("Resolve missing or unreadable audio before correcting durations")
        corrections = collect_corrections(root, audit)
        report = {
            "status": "decoded",
            "policy": "Correct only discrepancies >50 ms using complete decoded audio; retain source metadata and all audio files",
            "total_corrected_records": len(corrections),
            "complete_waveforms_decoded": len(corrections),
            "corrections": corrections,
        }
        write_json(audit_dir / "audio_audit_before_duration_repair.json", audit)
        write_json(report_path, report)
    report["languages"] = apply_corrections(root, report["corrections"])
    report["status"] = "ok"
    write_json(report_path, report)
    print(f"Corrected {report['total_corrected_records']} durations. Rerun audio audit and config generation.")


if __name__ == "__main__":
    main()
