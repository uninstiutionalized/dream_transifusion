#!/usr/bin/env python3
"""Rebase selected Emilia metadata and build SenSE online-training manifests.

Run after extracting metadata.tar.zst. Audio extraction may run concurrently;
this step validates metadata, not the presence or decodability of every MP3.
The separate audit_emilia_audio.py command verifies the extracted audio.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path, PurePosixPath


def compare_original_filters(task):
    root, language, constants = task
    counts, hours, examples = Counter(), Counter(), {}
    code = language.lower()
    length = 2 if language == "ZH" else 4
    with (root / "metadata" / f"{language}.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            duration, text = float(row["duration"]), row["text"]
            counts["input"] += 1
            hours["input"] += duration / 3600
            reasons = []
            if not 0.4 <= duration <= 30:
                reasons.append("duration")
            else:
                if row["wav"].split("/")[1] in constants[f"out_{code}"]:
                    reasons.append("speaker_blocklist")
                if any(char in text for char in constants[f"{code}_filters"]):
                    reasons.append("text_language_filter")
                # Same n-gram count and tolerance as sense.model.utils.repetition_found.
                if any(n > 10 for n in Counter(text[i : i + length] for i in range(len(text) - length + 1)).values()):
                    reasons.append("repetition_filter")
            labels = ["excluded_union", *reasons] if reasons else ["retained"]
            for label in labels:
                counts[label] += 1
                hours[label] += duration / 3600
            for reason in reasons:
                examples.setdefault(reason, [])
                if len(examples[reason]) < 10:
                    examples[reason].append(row["id"])
            if counts["input"] % 500_000 == 0:
                print(f"FILTER AUDIT {language}: {counts['input']:,}", flush=True)
    return {"language": language, "counts": dict(counts), "hours": dict(hours), "examples": examples}


def audit_original_filters(root: Path):
    source = Path(__file__).resolve().parents[1] / "src/sense/train/datasets/prepare_emilia_se.py"
    constants = {}
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in {"out_en", "out_zh", "en_filters", "zh_filters"}:
                constants[key] = ast.literal_eval(node.value)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(compare_original_filters, [(root, lang, constants) for lang in ["EN", "ZH"]]))
    report = {
        "reference_script": str(source),
        "reference_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "scope": "Speaker, character, repetition and duration rules in prepare_emilia_se.py; token availability excluded",
        "policy": "Audit only; converted manifests retain all selected source records",
        "languages": results,
    }
    output = root / "prepared/audit/original_preparer_comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")


def relative_audio_path(row: dict, language: str) -> str:
    wav = PurePosixPath(row["wav"])
    if wav.is_absolute() or ".." in wav.parts or wav.suffix.lower() != ".mp3":
        raise ValueError(f"Invalid relative audio path: {wav}")
    if str(row["language"]).upper() != language or wav.stem != row["id"] or not row["id"].startswith(language + "_"):
        raise ValueError(f"Language/id/path mismatch: {row['id']}")
    return str(PurePosixPath(language) / wav)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--legacy-filter-audit-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.legacy_filter_audit_only:
        audit_original_filters(root)
        return
    prepared = root / "prepared"
    for directory in ["metadata", "manifests", "duration_index", "audit"]:
        (prepared / directory).mkdir(parents=True, exist_ok=True)
    summary = json.loads((root / "metadata/summary.json").read_text())
    languages = sorted(summary["languages"])
    results = {}
    csv.field_size_limit(10 * 1024 * 1024)
    with (root / "audio_files.list").open() as audio_list, (root / "metadata/all.tsv").open() as tsv_file:
        tsv = csv.DictReader(tsv_file, delimiter="\t", quoting=csv.QUOTE_NONE)
        for language in languages:
            name = f"emilia_{language.lower()}"
            seen_ids, durations = set(), {}
            fields = Counter()
            hours = 0.0
            min_duration, max_duration, min_mos, max_mos = math.inf, 0.0, math.inf, 0.0
            outside_legacy_range = 0
            outside_preparer_range = 0
            above_30s = 0
            empty_text = 0
            metadata_source = root / "metadata" / f"{language}.jsonl"
            adapted = prepared / "metadata" / f"{language}.jsonl"
            temporary = adapted.with_suffix(".jsonl.tmp")
            with metadata_source.open() as source, temporary.open("w") as target:
                for number, line in enumerate(source, 1):
                    row = json.loads(line)
                    required = {"id", "wav", "duration", "language", "dnsmos", "audio_path", "text"}
                    if not required.issubset(row):
                        raise ValueError(f"{language}:{number} missing fields {required - row.keys()}")
                    rel = relative_audio_path(row, language)
                    duration, mos = float(row["duration"]), float(row["dnsmos"])
                    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(mos) or mos <= 3.4:
                        raise ValueError(f"Invalid duration/DNSMOS: {language}:{number}")
                    if row["id"] in seen_ids or rel in durations:
                        raise ValueError(f"Duplicate id or path: {language}:{number}: {rel}")
                    seen_ids.add(row["id"])
                    durations[rel] = duration
                    listed = next(audio_list, "").strip()
                    if listed != rel:
                        raise ValueError(f"audio_files.list differs at {language}:{number}: {listed!r} != {rel!r}")
                    table_row = next(tsv, None)
                    if table_row is None or any(
                        table_row[key] != str(row[key]) for key in ["id", "wav", "language", "audio_path"]
                    ):
                        raise ValueError(f"all.tsv differs at {language}:{number}")
                    if not math.isclose(float(table_row["duration"]), duration, abs_tol=1e-6) or not math.isclose(
                        float(table_row["dnsmos"]), mos, abs_tol=1e-6
                    ):
                        raise ValueError(f"all.tsv duration/DNSMOS differs at {language}:{number}")
                    fields.update(row.keys())
                    hours += duration / 3600
                    min_duration, max_duration = min(min_duration, duration), max(max_duration, duration)
                    min_mos, max_mos = min(min_mos, mos), max(max_mos, mos)
                    outside_legacy_range += not 0.3 <= duration <= 60
                    outside_preparer_range += not 0.4 <= duration <= 30
                    above_30s += duration > 30
                    empty_text += not str(row["text"]).strip()
                    row["original_audio_path"] = row["audio_path"]
                    row["audio_path"] = str(root / "audio" / rel)
                    target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    if number % 250_000 == 0:
                        print(f"METADATA {language}: {number:,}", flush=True)
            expected = summary["languages"][language]
            if len(durations) != expected["records"] or not math.isclose(hours, expected["hours"], abs_tol=1e-4):
                raise ValueError(f"Summary mismatch for {language}")
            temporary.replace(adapted)
            manifest_path = prepared / "manifests" / f"{name}.json"
            manifest = {
                "name": name,
                "root": str(root / "audio"),
                "num_files": len(durations),
                "duration_hours": hours,
                "duration_hours_source": "Emilia metadata duration",
                "selection": "dnsmos > 3.40",
                "language": language.lower(),
                "files": list(durations),
            }
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + "\n")
            index = {
                "name": name,
                "root": str(root / "audio"),
                "filelist": str(manifest_path),
                "unit": "seconds",
                "method": "Emilia metadata (audio audited separately)",
                "num_files": len(durations),
                "duration_hours": hours,
                "durations": durations,
            }
            (prepared / "duration_index" / f"{name}.durations.json").write_text(
                json.dumps(index, separators=(",", ":")) + "\n"
            )
            results[language] = {
                "records": len(durations),
                "hours": hours,
                "duration_min": min_duration,
                "duration_max": max_duration,
                "dnsmos_min": min_mos,
                "dnsmos_max": max_mos,
                "empty_text": empty_text,
                "outside_legacy_loader_0_3_to_60": outside_legacy_range,
                "outside_original_preparer_0_4_to_30": outside_preparer_range,
                "above_30s": above_30s,
                "field_counts": dict(fields),
                "duplicate_ids": 0,
                "duplicate_paths": 0,
            }
            print(f"DONE METADATA {language}: {len(durations):,} records / {hours:.2f} hours", flush=True)
        if next(audio_list, None) is not None or next(tsv, None) is not None:
            raise ValueError("Extra records in audio_files.list or all.tsv")
    checksums = []
    for line in (root / "sha256_metadata_models_code.txt").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        digest = hashlib.sha256()
        with (root / name).open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Metadata/model/code checksum mismatch: {name}")
        checksums.append(name)
    report = {
        "status": "ok",
        "languages": results,
        "total_records": sum(x["records"] for x in results.values()),
        "total_hours": sum(x["hours"] for x in results.values()),
        "metadata_checksums_verified": checksums,
        "audio_files_list_matches_jsonl": True,
        "all_tsv_matches_jsonl": True,
        "language_id_prefix_mismatches": 0,
        "global_ids_unique": True,
        "missing_legacy_training_fields": ["degraded_audio_path", "audio_token"],
        "audio_verification": "See audio_audit.json; metadata validation alone does not prove audio availability.",
    }
    (prepared / "audit/metadata_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"ALL METADATA DONE: {report['total_records']:,} records", flush=True)


if __name__ == "__main__":
    main()
