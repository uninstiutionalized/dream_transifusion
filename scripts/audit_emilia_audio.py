#!/usr/bin/env python3
"""Verify every extracted MP3 header and match the archive inventory to metadata.

This may run while extract_emilia_transport.py is working: only archives with
successful SHA256 receipts are examined. Full waveform decoding is sampled
uniformly across each archive; header checks and path coverage are exhaustive.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from collections import Counter
from itertools import islice
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf


def audit_archive(root: Path, name: str, count: int, decode_samples: int):
    receipt = json.loads((root / "_prepare/archives" / f"{name}.json").read_text())
    output = root / "prepared/audit/archives"
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / f"{name}.json"
    table_path = output / f"{name}.tsv"
    if report_path.exists() and table_path.exists():
        old = json.loads(report_path.read_text())
        if old.get("sha256") == receipt["sha256"] and old.get("status") == "ok":
            return old
    selected = {round(i * (count - 1) / max(1, decode_samples - 1)) for i in range(decode_samples)}
    rates, channels = Counter(), Counter()
    failures, samples = [], []
    total = 0
    print(f"AUDIT START {name}", flush=True)

    def inspect(item):
        position, line = item
        member = PurePosixPath(line.strip())
        if member.is_absolute() or ".." in member.parts or member.parts[0] != "audio":
            raise ValueError(f"Unexpected member path: {member}")
        path = root / str(member)
        rel = str(member.relative_to("audio"))
        try:
            info = sf.info(str(path))
            if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
                raise ValueError("Empty or invalid audio header")
            sample = None
            if position in selected:
                waveform, sr = sf.read(str(path), dtype="float32", always_2d=True)
                if waveform.shape != (info.frames, info.channels) or not np.isfinite(waveform).all():
                    raise ValueError("Decoded frame count/channels differ from header, or non-finite samples")
                sample = {
                    "path": rel,
                    "sample_rate": sr,
                    "frames": len(waveform),
                    "peak": float(np.abs(waveform).max()),
                }
            return rel, info.samplerate, info.frames, info.channels, sample, None
        except (OSError, RuntimeError, ValueError) as exc:
            return rel, 0, 0, 0, None, f"{type(exc).__name__}: {exc}"

    with (
        (root / "_prepare/archives" / f"{name}.members.txt").open() as listing,
        table_path.with_suffix(".tsv.tmp").open("w") as table,
        concurrent.futures.ThreadPoolExecutor(max_workers=8) as readers,
    ):
        entries = enumerate(line for line in listing if line.rstrip().endswith(".mp3"))
        while block := list(islice(entries, 1024)):
            for rel, sr, frames, channel_count, sample, error in readers.map(inspect, block):
                if error:
                    failures.append({"path": rel, "error": error})
                else:
                    rates[sr] += 1
                    channels[channel_count] += 1
                    table.write(f"{rel}\t{sr}\t{frames}\t{channel_count}\n")
                    if sample:
                        samples.append(sample)
                total += 1
                if total % 100_000 == 0:
                    print(f"AUDIT {name}: {total:,}/{count:,}", flush=True)
    table_path.with_suffix(".tsv.tmp").replace(table_path)
    result = {
        "archive": name,
        "sha256": receipt["sha256"],
        "status": "ok" if not failures and total == count else "failed",
        "files": total,
        "expected_files": count,
        "sample_rates": dict(rates),
        "channels": dict(channels),
        "failures": failures,
        "decoded_samples": samples,
    }
    report_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"AUDIT DONE {name}: {total:,}, failures={len(failures)}", flush=True)
    return result


def reconcile(root: Path, results: list[dict]):
    results = sorted(results, key=lambda result: result["archive"])
    languages = json.loads((root / "metadata/summary.json").read_text())["languages"]
    summaries = {}
    failures = []
    for language in sorted(languages):
        name = f"emilia_{language.lower()}"
        index_path = root / "prepared/duration_index" / f"{name}.durations.json"
        durations = json.loads(index_path.read_text())["durations"]
        remaining = set(durations)
        discrepancies = []
        mismatch_count = 0
        cfmlist = []
        cfm_by_rate = {}
        rate_counts, channel_counts = Counter(), Counter()
        eligible_hours = 0.0
        checked = 0
        max_delta = 0.0
        for result in results:
            if result["archive"].split("_")[1].split(".")[0] != language:
                continue
            failures.extend(result["failures"])
            with (root / "prepared/audit/archives" / f"{result['archive']}.tsv").open() as table:
                for line in table:
                    rel, sr, frames, channels = line.rstrip().split("\t")
                    sr, frames, channels = int(sr), int(frames), int(channels)
                    if rel not in remaining:
                        raise ValueError(f"Unexpected or duplicate extracted audio: {rel}")
                    remaining.remove(rel)
                    checked += 1
                    delta = abs(frames / sr - durations[rel])
                    max_delta = max(delta, max_delta)
                    if delta > 0.05:
                        mismatch_count += 1
                        if len(discrepancies) < 20:
                            discrepancies.append(
                                {"path": rel, "metadata": durations[rel], "decoded_header": frames / sr}
                            )
                    rate_counts[sr] += 1
                    channel_counts[channels] += 1
                    if sr >= 24_000:
                        cfmlist.append(rel)
                        cfm_by_rate.setdefault(sr, []).append(rel)
                        eligible_hours += durations[rel] / 3600
        summaries[language] = {
            "checked": checked,
            "missing": len(remaining),
            "missing_examples": sorted(remaining)[:20],
            "sample_rates": dict(rate_counts),
            "channels": dict(channel_counts),
            "duration_difference_max_seconds": max_delta,
            "duration_mismatches_over_50ms": mismatch_count,
            "duration_mismatch_examples": discrepancies,
            "duration_index_hours": sum(durations.values()) / 3600,
            "cfm_eligible_files": len(cfmlist),
            "cfm_eligible_hours": eligible_hours,
        }
        manifest = {
            "name": f"{name}_24k",
            "root": str(root / "audio"),
            "num_files": len(cfmlist),
            "duration_hours": eligible_hours,
            "duration_hours_source": "Emilia metadata; MP3 headers checked",
            "minimum_sample_rate": 24_000,
            "files": cfmlist,
        }
        (root / "prepared/manifests" / f"{name}_24k.json").write_text(
            json.dumps(manifest, separators=(",", ":")) + "\n"
        )
        for sr, paths in sorted(cfm_by_rate.items()):
            rate_manifest = {
                **manifest,
                "name": f"{name}_sr{sr}",
                "num_files": len(paths),
                "original_sample_rate": sr,
                "duration_hours": sum(durations[p] for p in paths) / 3600,
                "files": paths,
            }
            (root / "prepared/manifests" / f"{name}_sr{sr}.json").write_text(
                json.dumps(rate_manifest, separators=(",", ":")) + "\n"
            )
    report = {
        "status": "ok"
        if not failures and all(not x["missing"] and not x["duration_mismatches_over_50ms"] for x in summaries.values())
        else "failed",
        "header_checks": "every extracted MP3",
        "waveform_checks": "uniform sample within every audio archive",
        "total_header_checked": sum(x["checked"] for x in summaries.values()),
        "total_waveforms_decoded": sum(len(x["decoded_samples"]) for x in results),
        "languages": summaries,
        "failures": failures,
    }
    corrections_path = root / "prepared/audit/duration_corrections.json"
    if corrections_path.exists():
        corrections = json.loads(corrections_path.read_text())
        if corrections["status"] != "ok":
            raise RuntimeError("Duration corrections are incomplete; rerun repair_emilia_durations.py")
        report["duration_corrections"] = {
            "report": str(corrections_path),
            "corrected_records": corrections["total_corrected_records"],
            "additional_complete_waveforms_decoded": corrections["complete_waveforms_decoded"],
        }
    (root / "prepared/audit/audio_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"ALL AUDIO AUDIT DONE: {report['status']}, {report['total_header_checked']:,} headers", flush=True)
    if report["status"] != "ok":
        raise RuntimeError("Audio audit failed; see prepared/audit/audio_audit.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--transport", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--decode-samples-per-archive", type=int, default=16)
    args = parser.parse_args()
    root = args.root.resolve()
    pending = {
        name: int(count)
        for name, count in (
            line.split() for line in (args.transport / "archive_file_counts.tsv").read_text().splitlines()
        )
    }
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        while pending or jobs:
            for name in list(pending):
                receipt = root / "_prepare/archives" / f"{name}.json"
                if receipt.exists():
                    jobs[pool.submit(audit_archive, root, name, pending.pop(name), args.decode_samples_per_archive)] = (
                        name
                    )
            for future in list(jobs):
                if future.done():
                    results.append(future.result())
                    del jobs[future]
            if pending or jobs:
                time.sleep(10)
    while not (root / "prepared/audit/metadata_audit.json").exists():
        time.sleep(10)
    reconcile(root, results)


if __name__ == "__main__":
    main()
