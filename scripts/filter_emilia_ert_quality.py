#!/usr/bin/env python3
"""Filter ERT scores and create manifests referencing the aligned local audio."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def scores_pass(scores, thresholds):
    return all(math.isfinite(scores[k]) and scores[k] > v for k, v in thresholds.items())


def parse_scores(row, thresholds):
    result = {}
    for key in thresholds:
        try:
            result[key] = float(row[key])
        except (KeyError, TypeError, ValueError):
            result[key] = float("nan")
    return result


class Stats:
    def __init__(self, thresholds):
        self.thresholds = thresholds
        self.groups = {}

    def add(self, language, rate, seconds, scores):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid duration: {seconds}")
        for key in ("all", language, f"{language}_sr{rate}"):
            g = self.groups.setdefault(key, {
                "count": 0, "duration_seconds": 0.0,
                "score_min": {k: math.inf for k in self.thresholds},
                "score_sum": {k: 0.0 for k in self.thresholds},
            })
            g["count"] += 1
            g["duration_seconds"] += seconds
            for k, value in scores.items():
                g["score_min"][k] = min(g["score_min"][k], value)
                g["score_sum"][k] += value

    def export(self):
        result = {}
        for key, g in sorted(self.groups.items()):
            result[key] = {
                "count": g["count"], "duration_hours": g["duration_seconds"] / 3600,
                "score_min": g["score_min"],
                "score_mean": {k: v / g["count"] for k, v in g["score_sum"].items()},
            }
        return result


def dump_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ert-scp", type=Path, required=True)
    parser.add_argument("--local-metadata-dir", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dnsmos", type=float, default=3.4)
    parser.add_argument("--utmos", type=float, default=3.0)
    parser.add_argument("--nisqa", type=float, default=3.0)
    args = parser.parse_args()
    thresholds = {k: getattr(args, k) for k in ("dnsmos", "utmos", "nisqa")}
    if not all(math.isfinite(v) for v in thresholds.values()):
        parser.error("Thresholds must be finite")
    source_paths = sorted(args.local_metadata_dir.glob("*.jsonl"))
    if not args.ert_scp.is_file() or not source_paths or not args.audio_root.is_dir():
        parser.error("ERT metrics, local manifests, and audio root must exist")
    out = args.output_dir.resolve()
    audio_root = args.audio_root.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "metadata").mkdir()
    (out / "filelists").mkdir()
    selected_uids = set()
    full_stats = Stats(thresholds)
    full_counts = Counter()
    source_hash = hashlib.sha256()
    with args.ert_scp.open("rb") as src, (out / "metrics.scp").open("xb") as dst:
        header_bytes = src.readline()
        source_hash.update(header_bytes)
        header = header_bytes.decode("utf-8").rstrip("\r\n").split("\t")
        indices = {key: header.index(key) for key in ("uid", "fs", "length(s)", *thresholds)}
        dst.write(header_bytes)
        for line_number, line in enumerate(src, 2):
            source_hash.update(line)
            fields = line.decode("utf-8").rstrip("\r\n").split("\t")
            if len(fields) != len(header):
                raise ValueError(f"Malformed ERT row {line_number}")
            row = {k: fields[i] for k, i in indices.items()}
            scores = parse_scores(row, thresholds)
            full_counts["input"] += 1
            for k, threshold in thresholds.items():
                if math.isfinite(scores[k]) and scores[k] > threshold:
                    full_counts[f"pass_{k}_alone"] += 1
            if scores_pass(scores, thresholds):
                uid = row["uid"]
                if uid in selected_uids:
                    raise ValueError(f"Duplicate selected ERT UID: {uid}")
                selected_uids.add(uid)
                full_stats.add(uid[:2].lower(), int(row["fs"]), float(row["length(s)"]), scores)
                dst.write(line)
            if full_counts["input"] % 1000000 == 0:
                print(json.dumps({"phase": "ert", "read": full_counts["input"],
                                  "selected": len(selected_uids)}), flush=True)

    full_selected_count = len(selected_uids)
    local_stats = Stats(thresholds)
    local_counts = Counter()
    local_hashes = {}
    filelists = defaultdict(list)
    for path in source_paths:
        digest = hashlib.sha256()
        with path.open("rb") as src, (out / "metadata" / path.name).open("xb") as dst:
            for line in src:
                digest.update(line)
                row = json.loads(line)
                local_counts["input"] += 1
                scores = parse_scores(row["ert"], thresholds)
                if not scores_pass(scores, thresholds):
                    local_counts["rejected"] += 1
                    continue
                uid = row["ert_uid"]
                if uid != row["id"] or uid not in selected_uids:
                    raise ValueError(f"Duplicate or inconsistent aligned UID: {uid}")
                selected_uids.remove(uid)
                language = row["language"]
                if language != uid[:2].lower() or path.stem != language:
                    raise ValueError(f"Inconsistent language: {uid}")
                rate = int(row["ert"]["fs"])
                seconds = float(row["duration"])
                relative = Path(row["audio_path"]).relative_to(audio_root)
                if ".." in relative.parts:
                    raise ValueError(f"Audio path escapes root: {relative}")
                filelists[f"{language}_sr{rate}"].append(str(relative))
                local_stats.add(language, rate, seconds, scores)
                local_counts["selected"] += 1
                # Keep original metadata, including text and all ERT scores, byte-for-byte.
                dst.write(line)
                if local_counts["selected"] % 250000 == 0:
                    print(json.dumps({"phase": "local", **local_counts}), flush=True)
        local_hashes[str(path.resolve())] = digest.hexdigest()
        print(json.dumps({"phase": "local_file_done", "file": path.name,
                          **local_counts}), flush=True)

    local_export = local_stats.export()
    samples_checked = 0
    rng = random.Random(20261029)
    for name, files in sorted(filelists.items()):
        # Existing UID alignment supplies the inventory; verify reproducible samples on disk.
        indices = sorted({0, len(files) // 2, len(files) - 1,
                          *rng.sample(range(len(files)), min(32, len(files)))})
        for i in indices:
            if not (audio_root / files[i]).is_file():
                raise FileNotFoundError(audio_root / files[i])
        samples_checked += len(indices)
        dump_json(out / "filelists" / f"{name}.json", {
            "name": f"emilia_ert_quality_{name}", "root": str(audio_root),
            "num_files": len(files), "duration_hours": local_export[name]["duration_hours"],
            "duration_hours_source": "aligned local metadata duration, before runtime cropping",
            "language": name.split("_sr")[0], "original_sample_rate": int(name.split("_sr")[1]),
            "score_source": "Emilia_ERT/metrics.scp", "thresholds_strict_gt": thresholds,
            "files": files,
        })
    if local_counts["selected"] + len(selected_uids) != full_selected_count:
        raise AssertionError("Full/local selected counts disagree")
    summary = {
        "dataset": "Emilia ERT " + ", ".join(f"{k.upper()} > {v:g}" for k, v in thresholds.items()),
        "created_utc": datetime.now(timezone.utc).isoformat(), "status": "complete",
        "output_dir": str(out), "thresholds_strict_gt": thresholds,
        "combination": "AND; exclude missing, nonnumeric, NaN and infinite scores",
        "score_source": str(args.ert_scp.resolve()), "score_source_sha256": source_hash.hexdigest(),
        "local_metadata_dir": str(args.local_metadata_dir.resolve()),
        "local_source_sha256": local_hashes, "audio_root": str(audio_root),
        "full_ert": {"counts": dict(full_counts), "selected": full_stats.export()},
        "local_audio": {"counts": dict(local_counts), "selected": local_export},
        "selected_without_aligned_local_audio": len(selected_uids),
        "audio_validation": {"method": "first/middle/last plus up to 32 seeded random files per language/sample-rate",
                             "samples_checked": samples_checked, "missing": 0,
                             "full_audio_scan": False},
        "duration_policy": "No duration or sample-rate filter; original segments retained; no audio copied or cropped",
        "metadata_policy": "Local JSONL rows preserved byte-for-byte; ert scores determine membership",
        "entrypoints": {"all_ert_selected_metadata": "metrics.scp", "local_audio_metadata": "metadata/*.jsonl",
                        "local_audio_filelists": "filelists/*.json"},
    }
    dump_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
