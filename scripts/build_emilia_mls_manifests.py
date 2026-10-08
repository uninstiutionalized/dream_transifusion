#!/usr/bin/env python3
"""Build the Emilia + MLS speech pool using a strict DNSMOS threshold.

Reuse Emilia's supplied `dnsmos` and MLS's calibrated `OVRL`; do not use
P808_MOS/OVRL_raw, the former SIG/BAK gates, or transcript-based exemptions.
Noise and RIR sources are copied unchanged from the previous recipe.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path, PurePosixPath
import stat
from typing import Iterable

import yaml

REPO = Path(__file__).resolve().parents[1]
EMILIA_LANGUAGES = ("EN", "ZH", "DE", "FR", "JA", "KO")
MLS_LANGUAGES = {"german": "de", "dutch": "nl", "french": "fr", "spanish": "es",
                 "italian": "it", "portuguese": "pt", "polish": "pl"}


def relative_path(value: str) -> str:
    value = str(value)
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or ".." in path.parts or "\\" in value
            or str(path) != value or "\n" in value or "\r" in value):
        raise ValueError(f"Unsafe/noncanonical relative path: {value!r}")
    return value


def select_records(records: Iterable[tuple[str, object, object]], threshold: float):
    """Return retained durations and auditable counts; reject missing/nonfinite MOS."""
    durations = {}
    seen = set()
    scores = []
    rejected = {"quality": 0, "invalid_score": 0, "invalid_duration": 0}
    for rel, score, duration in records:
        rel = relative_path(rel)
        if rel in seen:
            raise ValueError(f"Duplicate audio path: {rel}")
        seen.add(rel)
        try:
            score = float(score)
        except (ValueError, TypeError):
            score = math.nan
        if not math.isfinite(score):
            rejected["invalid_score"] += 1
            continue
        if score <= threshold:
            rejected["quality"] += 1
            continue
        try:
            duration = float(duration)
        except (ValueError, TypeError):
            duration = math.nan
        if not math.isfinite(duration) or duration <= 0:
            rejected["invalid_duration"] += 1
            continue
        durations[rel] = duration
        scores.append(score)
    if not durations:
        raise ValueError("No audio survived the quality/duration checks")
    return durations, {"input_files": len(seen), "kept_files": len(durations),
                       "rejected": rejected, "threshold": threshold, "operator": ">",
                       "score_min": min(scores), "score_max": max(scores),
                       "score_mean": math.fsum(scores) / len(scores),
                       "duration_hours": math.fsum(durations.values()) / 3600}


def emilia_records(path: Path, language: str):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["language"].lower() != language.lower():
                raise ValueError(f"Wrong language in {path}: {row['language']}")
            # Ignore stale GPFS audio_path; wav is relative to this language's root.
            yield row["wav"], row.get("dnsmos"), row.get("duration")


def raw_emilia_records(root: Path, language: str):
    """Read only immediate batch JSONLs; never walk the audio tree."""
    root = root.resolve(strict=True)
    paths = sorted(root.glob("*.jsonl"))
    if not paths:
        raise ValueError(f"No readable batch metadata under {root}")
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"Refusing metadata symlink: {path}")
        yield from emilia_records(path, language)


def mls_records(parent: dict, scores_path: Path):
    expected = set(parent["files"])
    if len(expected) != parent["num_files"]:
        raise ValueError("Parent manifest count/uniqueness mismatch")
    seen = set()
    with scores_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"utt_id", "OVRL", "len_in_sec"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing MLS score columns: {scores_path}")
        for row in reader:
            rel = row["utt_id"]
            if rel not in expected:
                raise ValueError(f"Score not in training parent: {rel}")
            seen.add(rel)
            yield rel, row["OVRL"], row["len_in_sec"]
    if seen != expected:
        raise ValueError(f"Missing DNSMOS scores for {len(expected - seen)} training files")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
    tmp.replace(path)


def config_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def write_source(name, language, root, records, provenance, args):
    durations, stats = select_records(records, args.threshold)
    stats.update(name=name, language=language, root=str(root), **provenance)
    files = list(durations)
    manifest = args.out_dir / f"{name}.json"
    write_json(manifest, {"name": name, "root": str(root), "num_files": len(files),
                         "duration_hours": stats["duration_hours"],
                         "duration_hours_source": "retained metadata durations",
                         "filter": {**provenance, "operator": ">", "threshold": args.threshold},
                         "files": files})
    write_json(args.duration_dir / f"{name}.durations.json",
               {"name": name, "unit": "seconds", "num_files": len(files),
                "duration_hours": stats["duration_hours"], "durations": durations})
    print(f"{name}: {len(files):,}/{stats['input_files']:,} files, "
          f"{stats['duration_hours']:.3f} h, min MOS {stats['score_min']:.9f}", flush=True)
    return {"name": name, "type": "filelist", "filelist": config_path(manifest),
            "weight": round(stats["duration_hours"], 8), "language": language,
            "duration_hours": round(stats["duration_hours"], 8)}, stats


def build(args):
    previous = yaml.safe_load(args.previous_config.read_text())
    specs, stats = [], []
    for lang in args.emilia_languages:
        metadata_root = args.emilia_root / lang
        spec, row = write_source(
            f"emilia_{lang.lower()}", lang.lower(), metadata_root,
            raw_emilia_records(metadata_root, lang),
            {"corpus": "Emilia", "metadata_root": str(metadata_root),
             "metadata_pattern": "*.jsonl", "score_field": "dnsmos"}, args)
        specs.append(spec)
        stats.append(row)
    for name, lang in MLS_LANGUAGES.items():
        source = f"mls_{name}"
        parent_path = args.parent_dir / f"{source}.json"
        parent = json.loads(parent_path.read_text())
        if Path(parent["root"]).name != "train":
            raise ValueError(f"MLS root must be the official train split: {parent['root']}")
        scores_path = args.scores_dir / source / "dnsmos.csv"
        spec, row = write_source(
            source, lang, Path(parent["root"]).resolve(strict=True), mls_records(parent, scores_path),
            {"corpus": "MLS", "parent_manifest": str(parent_path),
             "scores": str(scores_path), "score_field": "OVRL", "split": "train"}, args)
        specs.append(spec)
        stats.append(row)
    total_hours = math.fsum(x["duration_hours"] for x in stats)
    for row in stats:
        row["sampling_probability"] = row["duration_hours"] / total_hours
    summary = {"created_at": datetime.now(timezone.utc).isoformat(), "threshold": args.threshold,
               "emilia_raw_root": str(args.emilia_root), "emilia_languages": args.emilia_languages,
               "operator": ">", "sampling": "source probability proportional to retained duration",
               "num_files": sum(x["kept_files"] for x in stats), "duration_hours": total_hours,
               "sources": stats}
    write_json(args.out_dir / "summary.json", summary)
    config = {"samples_per_epoch": previous["samples_per_epoch"],
              "duration_index_dir": config_path(args.duration_dir), "clean_sources": specs,
              "noise_sources": previous["noise_sources"], "rir_sources": previous["rir_sources"]}
    args.data_config.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.data_config.with_suffix(".yaml.tmp")
    tmp.write_text(
        f"# Emilia + MLS only; strict DNSMOS > {args.threshold:g}.\n"
        "# Emilia: supplied dnsmos; MLS: calibrated OVRL (official train split).\n"
        "# Source sampling weights equal retained hours; see docs/TRAINING_DATA.md.\n"
        "# Generated by scripts/build_emilia_mls_manifests.py; noise/RIR unchanged.\n"
        + yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    tmp.replace(args.data_config)
    print(f"TOTAL {summary['num_files']:,} files / {total_hours:.3f} h", flush=True)


def validate_source(spec: dict, duration_dir: Path):
    manifest = json.loads((REPO / spec["filelist"]).read_text())
    durations = json.loads((duration_dir / f"{spec['name']}.durations.json").read_text())["durations"]
    files = manifest["files"]
    if len(files) != manifest["num_files"] or len(set(files)) != len(files):
        raise ValueError(f"Count/uniqueness mismatch: {spec['name']}")
    if set(files) != durations.keys() or not all(math.isfinite(x) and x > 0 for x in durations.values()):
        raise ValueError(f"Duration coverage mismatch: {spec['name']}")
    root = Path(manifest["root"])
    def check_chunk(start):
        missing, examples, total_bytes = 0, [], 0
        for rel in files[start:start + 10_000]:
            path = root / relative_path(rel)
            try:
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
                    raise ValueError("Missing, empty, or non-regular audio")
                total_bytes += info.st_size
            except (OSError, ValueError):
                missing += 1
                if len(examples) < 5:
                    examples.append(str(path))
        return missing, examples, total_bytes

    # Bounded chunks avoid millions of Future objects and hide remote stat latency.
    with ThreadPoolExecutor(max_workers=8) as pool:
        chunks = list(pool.map(check_chunk, range(0, len(files), 10_000)))
    missing = sum(chunk[0] for chunk in chunks)
    examples = [path for chunk in chunks for path in chunk[1]][:5]
    total_bytes = sum(chunk[2] for chunk in chunks)
    result = {"name": spec["name"], "num_files": len(files), "missing_or_empty": missing,
              "examples": examples, "bytes": total_bytes, "duration_coverage": 1.0}
    print(json.dumps(result), flush=True)
    return result


def validate(args):
    config = yaml.safe_load(args.data_config.read_text())
    specs = config["clean_sources"]
    expected = {f"emilia_{x.lower()}" for x in args.emilia_languages} | {f"mls_{x}" for x in MLS_LANGUAGES}
    if {x["name"] for x in specs} != expected or len(specs) != len(expected):
        raise ValueError("Unexpected clean source set")
    summary = json.loads((args.out_dir / "summary.json").read_text())
    if summary["threshold"] != args.threshold or summary["operator"] != ">":
        raise ValueError("Wrong DNSMOS threshold/operator")
    for spec, row in zip(specs, summary["sources"]):
        if spec["name"] != row["name"] or not row["score_min"] > args.threshold:
            raise ValueError("Invalid retained score/source statistics")
        if not math.isclose(spec["weight"], row["duration_hours"], abs_tol=1e-7):
            raise ValueError("Source weights must match retained duration")
    previous = yaml.safe_load(args.previous_config.read_text())
    for key in ("noise_sources", "rir_sources"):
        if config[key] != previous[key]:
            raise ValueError(f"Changed {key}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda spec: validate_source(spec, REPO / config["duration_index_dir"]), specs))
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "sources": results,
              "num_files": sum(x["num_files"] for x in results),
              "missing_or_empty": sum(x["missing_or_empty"] for x in results)}
    write_json(args.out_dir / "validation.json", report)
    if report["missing_or_empty"]:
        raise RuntimeError(f"{report['missing_or_empty']} audio files missing/empty; do not train yet")
    print(f"VALIDATED: {report['num_files']:,} files, complete duration coverage", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emilia-raw-root", dest="emilia_root", type=Path, required=True,
                        help="Shared raw Emilia directory containing EN/, ZH/, DE/, etc.")
    parser.add_argument("--emilia-languages", nargs="+", choices=EMILIA_LANGUAGES, default=["EN", "ZH", "DE"])
    parser.add_argument("--threshold", type=float, default=3.4)
    parser.add_argument("--previous-config", type=Path, default=REPO / "configs/data/en_zh_mls_612_v2.yaml")
    parser.add_argument("--parent-dir", type=Path, default=REPO / "configs/manifests")
    parser.add_argument("--scores-dir", type=Path, default=REPO / "outputs/dnsmos_clean_speech/by_source")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--duration-dir", type=Path)
    parser.add_argument("--data-config", type=Path)
    parser.add_argument("--validate-only", action="store_true", help="Check all manifest paths and duration coverage after extraction")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not math.isfinite(args.threshold) or not 1 <= args.threshold <= 5:
        parser.error("threshold must be finite and in [1,5]")
    tag = f"emilia_mls_dnsmos_gt{args.threshold:g}".replace(".", "")
    args.out_dir = args.out_dir or REPO / "configs/manifests" / tag
    args.duration_dir = args.duration_dir or REPO / "configs/duration_index" / tag
    args.data_config = args.data_config or REPO / "configs/data" / f"{tag}.yaml"
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    validate(args) if args.validate_only else build(args)


if __name__ == "__main__":
    main()
