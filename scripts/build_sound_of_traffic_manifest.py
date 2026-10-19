#!/usr/bin/env python3
"""Build a filelist manifest from extracted Sound of Traffic field audio."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import soundfile as sf


DEFAULT_ROOT = Path(
    "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/Sound_of_Traffic"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--record", default="10700792")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.root / f"zenodo_{args.record}_field_recordings"
    if not source.is_dir():
        raise FileNotFoundError(source)
    expected_files = set()
    for location in [f'loc{i}' for i in range(1, 7)]:
        receipt = json.loads((source / f'.{location}.extracted.json').read_text())
        expected_files.update(p for p in receipt['files'] if p.endswith('.flac'))
    files = sorted(source / name for name in expected_files)
    if not files:
        raise RuntimeError(f"no FLAC files under {source}")
    rows = []
    total_seconds = 0.0
    sample_rates = Counter()
    channels = Counter()
    locations = Counter()
    location_seconds = Counter()
    split_seconds = Counter()
    channel_seconds = 0.0
    for path in files:
        info = sf.info(str(path))
        duration = float(info.frames) / float(info.samplerate)
        if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
            raise ValueError(f'invalid audio: {path}')
        rel = path.relative_to(source).as_posix()
        location = rel.split("/", 1)[0]
        rows.append({"path": rel, "duration_seconds": duration,
                     "sample_rate": int(info.samplerate), "channels": int(info.channels)})
        total_seconds += duration
        sample_rates[int(info.samplerate)] += 1
        channels[int(info.channels)] += 1
        locations[location] += 1
        location_seconds[location] += duration
        split_seconds[Path(rel).parts[1]] += duration
        channel_seconds += duration * info.channels
    output = args.output or (args.root / "sound_of_traffic_field.json")
    payload = {
        "name": "sound_of_traffic",
        "root": str(source),
        "num_files": len(rows),
        "duration_hours": total_seconds / 3600.0,
        "duration_hours_source": "soundfile headers",
        "source": f"Sound of Traffic / Zenodo {args.record}",
        "selection": "all extracted loc1-loc6 field recordings; original splits preserved",
        "content_filter": "none; raw full inventory, not certified speech-free",
        "sample_rates": dict(sample_rates),
        "channels": dict(channels),
        "locations": dict(locations),
        "location_hours": {key: value / 3600 for key, value in location_seconds.items()},
        "split_hours": {key: value / 3600 for key, value in split_seconds.items()},
        "channel_hours": channel_seconds / 3600,
        "duration_note": "duration_hours counts each multichannel recording once, not per channel",
        "files": [row["path"] for row in rows],
        "records": rows,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(output), "num_files": len(rows),
                      "hours": payload["duration_hours"],
                      "sample_rates": payload["sample_rates"],
                      "channels": payload["channels"],
                      "locations": payload["locations"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
