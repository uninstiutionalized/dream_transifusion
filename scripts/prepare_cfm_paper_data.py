#!/usr/bin/env python3
"""Pack audited Emilia and noise/RIR inventories for spawned online workers."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pack(destination, name, root, paths, source, durations=None):
    destination.mkdir(parents=True, exist_ok=True)
    descriptor = destination / f"{name}.packed.json"
    path_bytes = destination / f"{name}.paths"
    offsets = destination / f"{name}.offsets"
    duration_file = destination / f"{name}.durations"
    count, end, seconds = 0, 0, 0.0
    with path_bytes.open("wb") as data, offsets.open("wb") as index, duration_file.open("wb") as times:
        index.write(struct.pack("<Q", 0))
        for path in paths:
            duration = None if durations is None else float(durations[path])
            # Matches upstream preparation's lower bound. Long utterances are
            # cropped online at 30 seconds, as in the public dataset loader.
            if duration is not None and duration < 0.4:
                continue
            encoded = str(path).encode("utf-8")
            data.write(encoded)
            end += len(encoded)
            index.write(struct.pack("<Q", end))
            if duration is not None:
                times.write(struct.pack("<d", duration))
                seconds += duration
            count += 1
    if count == 0:
        raise ValueError(f"Empty inventory: {name}")
    info = {
        "format": "packed_paths_v1",
        "root": str(root),
        "num_files": count,
        "path_bytes": str(path_bytes),
        "offsets_u64le": str(offsets),
        "source_manifest": str(source),
        "source_sha256": digest(source),
    }
    if durations is not None:
        info.update(durations_f64le=str(duration_file), duration_hours=seconds / 3600)
    else:
        duration_file.unlink()
    descriptor.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({"name": name, "count": count, "hours": info.get("duration_hours")}), flush=True)
    return str(descriptor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--filtered-noise", type=Path)
    parser.add_argument("--languages", nargs="+", default=["en", "zh"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root / "prepared/paper_cfm").resolve()
    if (output / "data.json").exists():
        raise FileExistsError(f"Prepared data already exists: {output}; use another --output")
    data = {"format": "sense_paper_online_v1", "clean": [], "noise": {"original": []}, "rir": []}
    for lang in args.languages:
        duration_path = root / f"prepared/duration_index/emilia_{lang}.durations.json"
        durations = json.loads(duration_path.read_text())["durations"]
        for path in sorted((root / "prepared/manifests").glob(f"emilia_{lang}_sr*.json")):
            if int(path.stem.split("_sr")[-1]) < 24000:
                continue
            source = json.loads(path.read_text())
            descriptor = pack(output, path.stem, source["root"], source["files"], path, durations)
            info = json.loads(Path(descriptor).read_text())
            info.update(duration_source=str(duration_path), duration_source_sha256=digest(duration_path))
            Path(descriptor).write_text(json.dumps(info, indent=2) + "\n")
            data["clean"].append(descriptor)
        del durations
    for name in ("dns_noise", "demand_48k", "dns_rir"):
        path = root / f"prepared/manifests/assets/{name}.json"
        source = json.loads(path.read_text())
        descriptor = pack(output, name, source["root"], source["files"], path)
        (data["rir"] if name == "dns_rir" else data["noise"]["original"]).append(descriptor)
    esc_path = root.parent / "ESC-50/extracted_metadata.json"
    esc = json.loads(esc_path.read_text())["files"]
    esc_root = root.parent / "ESC-50/audio"
    esc_files = [str(Path(row["path"]).relative_to(esc_root)) for row in esc]
    data["noise"]["original"].append(pack(output, "esc50", esc_root, esc_files, esc_path))
    if args.filtered_noise:
        data["noise"]["filtered"] = []
        for name in ("dns_noise", "demand_48k", "esc50"):
            path = args.filtered_noise.resolve() / f"{name}.json"
            source = json.loads(path.read_text())
            data["noise"]["filtered"].append(pack(output, f"{name}_filtered", source["root"], source["files"], path))
    data["notes"] = {
        "clean_sampling": "Controlled by batch.sampling: duration grouping by default; no language rebalance",
        "noise_sampling": "Uniform over all files across the three datasets",
        "length": "Reject <0.4s; crop >30s online; mono; resample to 24k",
        "original_noise_hours": "Approximately 203.91h; NOT the unverified 700h in the paper",
    }
    (output / "data.json").write_text(json.dumps(data, indent=2) + "\n")
    print(output / "data.json", flush=True)


if __name__ == "__main__":
    main()
