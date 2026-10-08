#!/usr/bin/env python3
"""Build train-only side-car filelists for LibriTTS-R, FSD50K, and Expresso.

Existing full manifests and data configs are left untouched. New outputs live
alongside them under ``configs/manifests/``.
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

LIBRITTS_TRAIN_PREFIXES = ("train-clean-100/", "train-clean-360/", "train-other-500/")


def _load_duration_map(path: Path | None) -> dict[str, float]:
    if path is None or not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload.get("durations") or {}
    out: dict[str, float] = {}
    for key, value in raw.items():
        out[str(key)] = float(value)
        out.setdefault(Path(str(key)).stem, float(value))
    return out


def _sum_hours(rel_paths: list[str], duration_map: dict[str, float]) -> float | None:
    if not duration_map:
        return None
    total = 0.0
    missing = 0
    for rel in rel_paths:
        dur = duration_map.get(rel)
        if dur is None:
            dur = duration_map.get(Path(rel).stem)
        if dur is None:
            missing += 1
            continue
        total += float(dur)
    if missing:
        return None
    return total / 3600.0


def _probe_hours(paths: list[Path], workers: int) -> float:
    def _one(path: Path) -> float:
        import soundfile as sf

        info = sf.info(str(path))
        return float(info.frames) / float(info.samplerate)

    if workers <= 1:
        total = sum(_one(p) for p in paths)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            total = sum(pool.map(_one, paths, chunksize=64))
    return total / 3600.0


def _write_manifest(
    *,
    name: str,
    root: Path,
    files: list[str],
    out: Path,
    duration_hours: float | None,
    duration_hours_source: str | None,
    filter_meta: dict,
) -> dict:
    payload = {
        "name": name,
        "root": str(root),
        "num_files": len(files),
        "created_at": utc_now_iso(),
        "filter": filter_meta,
        "files": files,
    }
    if duration_hours is not None:
        payload["duration_hours"] = round(float(duration_hours), 1)
        payload["duration_hours_source"] = duration_hours_source
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp.replace(out)
    return {
        "output": str(out.resolve()),
        "name": name,
        "num_files": len(files),
        "duration_hours": payload.get("duration_hours"),
        "duration_hours_source": duration_hours_source,
        "filter": filter_meta,
    }


def build_libritts_r_train(
    parent: Path,
    out: Path,
    duration_index: Path | None,
) -> dict:
    del duration_index  # avoid loading the multi-GB-adjacent JSON into memory
    source = load_filelist_manifest(parent)
    kept = [rel for rel in source.files if rel.startswith(LIBRITTS_TRAIN_PREFIXES)]
    return _write_manifest(
        name="libritts_r_train",
        root=source.root,
        files=kept,
        out=out,
        duration_hours=552.6,
        duration_hours_source="DATASETS.md_train_splits_552.6h",
        filter_meta={
            "parent_manifest": str(parent.resolve()),
            "keep_path_prefixes": list(LIBRITTS_TRAIN_PREFIXES),
            "parent_num_files": len(source.files),
            "excluded_num_files": len(source.files) - len(kept),
        },
    )


def build_fsd50k_train(
    parent: Path,
    out: Path,
    *,
    compute_duration: bool,
    workers: int,
) -> dict:
    source = load_filelist_manifest(parent)
    gt_dir = source.root / "FSD50K.ground_truth"
    train_stems: set[str] = set()
    with (gt_dir / "dev.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("split") or "").strip() != "train":
                continue
            fname = str(row.get("fname") or "").strip()
            if fname:
                train_stems.add(Path(fname).stem)

    kept: list[str] = []
    for rel in source.files:
        if not rel.startswith("FSD50K.dev_audio/"):
            continue
        if Path(rel).stem not in train_stems:
            continue
        kept.append(rel)

    hours = None
    source_label = None
    if compute_duration:
        hours = _probe_hours([source.root / rel for rel in kept], workers)
        source_label = "soundfile_header_sum"
    elif source.duration_hours is not None and source.files:
        hours = float(source.duration_hours) * len(kept) / len(source.files)
        source_label = "scaled_from_parent_manifest"

    return _write_manifest(
        name="fsd50k_train",
        root=source.root,
        files=kept,
        out=out,
        duration_hours=hours,
        duration_hours_source=source_label,
        filter_meta={
            "parent_manifest": str(parent.resolve()),
            "ground_truth": str(gt_dir),
            "keep": "FSD50K.dev_audio clips whose ground-truth split == train",
            "exclude": ["FSD50K.eval_audio", "dev.csv split=val"],
            "parent_num_files": len(source.files),
            "excluded_num_files": len(source.files) - len(kept),
            "train_stems_in_gt": len(train_stems),
        },
    )


def _expresso_train_ids(split_file: Path) -> set[str]:
    ids: set[str] = set()
    with split_file.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ids.add(line.split("\t", 1)[0].split(maxsplit=1)[0])
    return ids


def build_expresso_train(
    parent: Path,
    out: Path,
    split_file: Path,
    duration_index: Path | None,
) -> dict:
    source = load_filelist_manifest(parent)
    allowed = _expresso_train_ids(split_file)
    kept = [rel for rel in source.files if Path(rel).stem in allowed]
    duration_map = _load_duration_map(duration_index)
    hours = _sum_hours(kept, duration_map)
    source_label = "duration_index" if hours is not None else None
    if hours is None and source.duration_hours is not None and source.files:
        hours = float(source.duration_hours) * len(kept) / len(source.files)
        source_label = "scaled_from_parent_manifest"
    return _write_manifest(
        name="expresso_train",
        root=source.root,
        files=kept,
        out=out,
        duration_hours=hours,
        duration_hours_source=source_label,
        filter_meta={
            "parent_manifest": str(parent.resolve()),
            "split_file": str(split_file.resolve()),
            "keep": "read clips whose stem appears in official Expresso train.txt",
            "parent_num_files": len(source.files),
            "excluded_num_files": len(source.files) - len(kept),
            "train_ids_in_split_file": len(allowed),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute-fsd50k-duration", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--only",
        choices=("libritts_r", "fsd50k", "expresso", "all"),
        default="all",
    )
    args = parser.parse_args()

    reports = []
    if args.only in ("libritts_r", "all"):
        reports.append(
            build_libritts_r_train(
                REPO_ROOT / "configs/manifests/libritts_r.json",
                REPO_ROOT / "configs/manifests/libritts_r_train.json",
                None,
            )
        )
    if args.only in ("fsd50k", "all"):
        reports.append(
            build_fsd50k_train(
                REPO_ROOT / "configs/manifests/fsd50k.json",
                REPO_ROOT / "configs/manifests/fsd50k_train.json",
                compute_duration=bool(args.compute_fsd50k_duration),
                workers=max(1, int(args.workers)),
            )
        )
    if args.only in ("expresso", "all"):
        reports.append(
            build_expresso_train(
                REPO_ROOT / "configs/manifests/expresso.json",
                REPO_ROOT / "configs/manifests/expresso_train.json",
                Path("/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/expresso/splits/train.txt"),
                REPO_ROOT / "configs/duration_index/expresso.durations.json",
            )
        )
    print(json.dumps({"status": "ok", "manifests": reports}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
