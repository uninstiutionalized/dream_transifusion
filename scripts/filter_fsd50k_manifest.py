#!/usr/bin/env python3
"""Build an FSD50K filelist that drops clips labeled Human_voice.

Existing SE data configs keep pointing at the full ``fsd50k.json`` for
reproducibility. This script only writes a side-car filtered manifest for
optional later experiments.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from online_degrade_pairs.filelist_manifest import load_filelist_manifest, utc_now_iso

EXCLUDE_LABEL = "Human_voice"


def _human_voice_stems(ground_truth_dir: Path) -> set[str]:
    stems: set[str] = set()
    for name in ("dev.csv", "eval.csv"):
        path = ground_truth_dir / name
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if "fname" not in (reader.fieldnames or []) or "labels" not in (reader.fieldnames or []):
                raise ValueError(f"{path} missing fname/labels columns")
            for row in reader:
                fname = str(row.get("fname") or "").strip()
                labels = str(row.get("labels") or "")
                if not fname:
                    continue
                label_set = {part.strip() for part in labels.split(",") if part.strip()}
                if EXCLUDE_LABEL in label_set:
                    stems.add(Path(fname).stem)
    return stems


def _probe_hours(paths: list[Path], workers: int) -> float:
    def _one(path: Path) -> float:
        import soundfile as sf

        info = sf.info(str(path))
        return float(info.frames) / float(info.samplerate)

    if workers <= 1:
        total = sum(_one(path) for path in paths)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            total = sum(pool.map(_one, paths, chunksize=64))
    return total / 3600.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in-manifest",
        type=Path,
        default=REPO_ROOT / "configs/manifests/fsd50k.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "configs/manifests/fsd50k_no_human_voice.json",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=None,
        help="Defaults to <manifest.root>/FSD50K.ground_truth",
    )
    parser.add_argument("--compute-duration", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    source = load_filelist_manifest(args.in_manifest)
    ground_truth = (
        args.ground_truth.expanduser().resolve()
        if args.ground_truth is not None
        else source.root / "FSD50K.ground_truth"
    )
    excluded = _human_voice_stems(ground_truth)
    kept: list[str] = []
    dropped = 0
    for rel in source.files:
        if Path(rel).stem in excluded:
            dropped += 1
            continue
        kept.append(rel)

    duration_hours = None
    duration_source = None
    if args.compute_duration:
        abs_paths = [source.root / rel for rel in kept]
        duration_hours = round(_probe_hours(abs_paths, max(1, int(args.workers))), 1)
        duration_source = "soundfile_header_sum"
    elif source.duration_hours is not None and source.files:
        # Scale the parent inventory hours by kept/total clip count.
        duration_hours = round(float(source.duration_hours) * len(kept) / len(source.files), 1)
        duration_source = "scaled_from_parent_manifest"
    else:
        # Fall back to DATASETS.md full-set hours when the parent has no duration field.
        parent_hours = 108.6
        duration_hours = round(parent_hours * len(kept) / len(source.files), 1)
        duration_source = "scaled_from_DATASETS.md_full_set_108.6h"

    payload = {
        "name": "fsd50k_no_human_voice",
        "root": str(source.root),
        "num_files": len(kept),
        "duration_hours": duration_hours,
        "duration_hours_source": duration_source,
        "created_at": utc_now_iso(),
        "filter": {
            "parent_manifest": str(args.in_manifest.expanduser().resolve()),
            "ground_truth": str(ground_truth),
            "exclude_labels": [EXCLUDE_LABEL],
            "parent_num_files": len(source.files),
            "excluded_num_files": dropped,
            "excluded_stems_in_gt": len(excluded),
        },
        "files": kept,
    }
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp.replace(out)

    print(
        json.dumps(
            {
                "status": "ok",
                "output": str(out.resolve()),
                "parent_num_files": len(source.files),
                "kept": len(kept),
                "excluded": dropped,
                "excluded_fraction": round(dropped / max(1, len(source.files)), 4),
                "duration_hours": duration_hours,
                "duration_hours_source": duration_source,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
