#!/usr/bin/env python3
"""Build a local-audio JSONL manifest for the Emilia ERT UID intersection."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


NUMERIC_ERT_FIELDS = {
    "fs",
    "length_s",
    "length(s)",
    "silerovad",
    "webrtcvad",
    "confidence",
    "dnsmos",
    "scoreq",
    "squim_pesq",
    "squim_sisdr",
    "squim_stoi",
    "srmr",
    "vqscore",
    "wadasnr",
    "distillmos",
    "utmos",
    "dnsmos_pro",
    "nisqa",
    "sigmos_ovrl",
    "sigmos_col",
    "sigmos_disc",
    "sigmos_loud",
    "sigmos_noise",
    "sigmos_reverb",
    "sigmos_sig",
    "ced",
    "flexsed",
    "panns",
    "speaker_count",
    "overlap_ratio",
}


def parse_value(name: str, value: str):
    if name not in NUMERIC_ERT_FIELDS:
        return value
    if value in {"", "NA", "null", "None"}:
        return None
    try:
        if name in {"fs", "speaker_count"}:
            return int(float(value))
        return float(value)
    except ValueError:
        return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata-dir",
        default="/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/"
        "sense_emilia_selected_20261005/prepared/metadata",
    )
    parser.add_argument(
        "--ert-scp",
        default="/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/"
        "Emilia_ERT/metrics.scp",
    )
    parser.add_argument(
        "--output-dir",
        default="/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/"
        "Emilia_ERT/uid_intersection_20261016",
    )
    args = parser.parse_args()
    metadata_dir = Path(args.metadata_dir)
    ert_scp = Path(args.ert_scp)
    output_dir = Path(args.output_dir)
    metadata_out = output_dir / "metadata"
    metadata_out.mkdir(parents=True, exist_ok=True)

    local = {}
    local_counts = Counter()
    for path in sorted(metadata_dir.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                uid = row["id"]
                local[uid] = {
                    "id": uid,
                    "wav": row.get("wav"),
                    "audio_path": row.get("audio_path"),
                    "text": row.get("text", ""),
                    "duration": row.get("duration"),
                    "speaker": row.get("speaker"),
                    "language": row.get("language"),
                    "filter_threshold": row.get("filter_threshold"),
                }
                local_counts[row.get("language", "")] += 1

    output_handles = {}
    counts = Counter()
    seconds = Counter()
    ert_header = None
    duplicate_ert = 0
    seen_ert = set()
    try:
        with ert_scp.open("r", encoding="utf-8", newline="") as handle:
            ert_header = handle.readline().rstrip("\n").split("\t")
            for line_number, line in enumerate(handle, start=2):
                fields = line.rstrip("\n").split("\t")
                if len(fields) != len(ert_header):
                    raise ValueError(
                        f"line {line_number}: expected {len(ert_header)} columns, "
                        f"got {len(fields)}"
                    )
                uid = fields[1]
                row = local.get(uid)
                if row is None:
                    continue
                if uid in seen_ert:
                    duplicate_ert += 1
                    continue
                seen_ert.add(uid)
                language = row.get("language") or uid[:2].lower()
                if language not in output_handles:
                    output_handles[language] = (metadata_out / f"{language}.jsonl").open(
                        "w", encoding="utf-8", buffering=8 * 1024 * 1024
                    )

                ert = {}
                for name, value in zip(ert_header, fields):
                    if name == "uid":
                        continue
                    if name == "path":
                        name = "tar_locator"
                    elif name == "length(s)":
                        name = "length_s"
                    ert[name] = parse_value(name if name != "tar_locator" else "path", value)

                output = dict(row)
                output["data_source"] = "emilia_ert_uid_intersection_20261016"
                output["ert_uid"] = uid
                output["ert"] = ert
                output_handles[language].write(
                    json.dumps(output, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                counts[language] += 1
                seconds[language] += float(fields[4])
    finally:
        for handle in output_handles.values():
            handle.close()

    summary = {
        "dataset": "Emilia ERT UID intersection",
        "metadata_source": str(metadata_dir),
        "ert_scp": str(ert_scp),
        "output_dir": str(output_dir),
        "match_key": "metrics.scp.uid == local_jsonl.id",
        "count": sum(counts.values()),
        "duration_hours": sum(seconds.values()) / 3600,
        "by_language": {
            lang: {"count": counts[lang], "duration_hours": seconds[lang] / 3600}
            for lang in sorted(counts)
        },
        "local_source_count": sum(local_counts.values()),
        "duplicate_ert_uids_skipped": duplicate_ert,
        "ert_fields": ert_header,
        "audio_policy": "Use local audio_path; ERT tar_locator is provenance only.",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
