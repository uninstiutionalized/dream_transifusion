#!/usr/bin/env python3
"""Publish a manifest for every original ESC-50 recording.

The existing non-vocal manifest is intentionally left unchanged.  This sidecar
manifest represents the full 50-category ESC-50 release (2,000 clips) for the
recipe that treats every ESC recording as an environmental noise source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/ESC-50"
        ),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    metadata = json.loads((source / "extracted_metadata.json").read_text())
    rows = []
    for row in metadata["files"]:
        path = Path(row["path"]).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append(
            {
                "path": path.relative_to(source).as_posix(),
                "category": row["category"],
                "duration_seconds": float(row["duration_seconds"]),
                "sample_rate": int(row["original_sample_rate"]),
            }
        )
    rows.sort(key=lambda row: row["path"])
    if len(rows) != 2000 or len({row["path"] for row in rows}) != 2000:
        raise ValueError(f"expected 2,000 unique recordings, found {len(rows)}")
    output = args.output or (source / "esc50_full.json")
    payload = {
        "format": "audio_paths_v1",
        "name": "esc50_full",
        "source": "ashraq/esc50 / ESC-50 official 50-category release",
        "source_root": str(source),
        "root": str(source),
        "selection": "all 50 categories; no human-vocal category removal",
        "num_files": len(rows),
        "duration_seconds": sum(row["duration_seconds"] for row in rows),
        "duration_hours": sum(row["duration_seconds"] for row in rows) / 3600.0,
        "duration_hours_source": "soundfile headers",
        "source_sha256": hashlib.sha256(
            "\n".join(row["path"] for row in rows).encode()
        ).hexdigest(),
        "files": [row["path"] for row in rows],
        "records": rows,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(output), "num_files": len(rows),
                      "hours": payload["duration_seconds"] / 3600}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
