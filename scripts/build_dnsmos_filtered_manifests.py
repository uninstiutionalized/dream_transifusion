#!/usr/bin/env python3
"""Build train-only clean-speech manifests from per-source DNSMOS scores."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from online_degrade_pairs.filelist_manifest import load_filelist_manifest

REGULAR_RULE = "OVRL >= 2.5 AND SIG >= 3.0 AND BAK >= 3.0"
MINORITY_RULE = "OVRL >= 2.0"
EXEMPT_RULE = "keep (DNSMOS is not used as a quality gate)"

MINORITY_SOURCES = frozenset({"urgent26_seniortalk", "urgent26_ears"})
FULLY_EXEMPT_SOURCES = frozenset({"dns_emotional", "dns_vocalset"})
EXPRESSO_EXEMPT_STYLES = frozenset({"whisper", "singing", "laughing"})
TECH_MIN_DURATION_SEC = 0.1
TECH_MAX_DURATION_SEC = 300.0
TECH_MIN_CENTERED_RMS_DBFS = -55.0
TECH_MAX_CLIPPED_FRACTION = 0.01
TECH_MAX_ABS_DC_OFFSET = 0.1
LIBRITTS_TRAIN_PREFIXES = (
    "train-clean-100/",
    "train-clean-360/",
    "train-other-500/",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-config",
        type=Path,
        default=REPO_ROOT / "configs/data/archive/en_zh_mls_612.yaml",
        help="Data YAML whose clean_sources define the parent manifests.",
    )
    parser.add_argument(
        "--scores-dir",
        type=Path,
        default=REPO_ROOT / "outputs/dnsmos_clean_speech/by_source",
        help="Directory containing <source>/dnsmos.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "configs/manifests/dnsmos_filtered",
        help="Destination for train-only filtered manifests and README.",
    )
    parser.add_argument(
        "--expresso-splits-dir",
        type=Path,
        default=Path(
            "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/expresso/splits"
        ),
    )
    parser.add_argument(
        "--technical-workers",
        type=int,
        default=8,
        help="Waveform-audit threads for DNSMOS-exempt atypical speech.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _load_clean_specs(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    specs = config.get("clean_sources")
    if not isinstance(specs, list) or not specs:
        raise ValueError(f"No clean_sources in {path}")
    return specs


def _load_scores(path: Path) -> dict[str, dict[str, Any]]:
    scores: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "utt_id",
            "filename",
            "len_in_sec",
            "OVRL",
            "SIG",
            "BAK",
            "P808_MOS",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        for row in reader:
            utt_id = str(row["utt_id"]).replace("\\", "/")
            if utt_id in scores:
                raise ValueError(f"Duplicate utt_id {utt_id!r} in {path}")
            scores[utt_id] = {
                "filename": row["filename"],
                "len_in_sec": float(row["len_in_sec"]),
                "OVRL": float(row["OVRL"]),
                "SIG": float(row["SIG"]),
                "BAK": float(row["BAK"]),
                "P808_MOS": float(row["P808_MOS"]),
            }
    return scores


def _load_split_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ids.add(line.split("\t", 1)[0].strip())
    return ids


def _expresso_style(rel: str) -> str:
    parts = Path(rel).parts
    if len(parts) < 3 or parts[0] != "read":
        raise ValueError(f"Unexpected Expresso path: {rel}")
    return parts[2].lower()


def _is_train_eligible(
    source: str,
    rel: str,
    expresso_splits: dict[str, set[str]],
) -> tuple[bool, str]:
    if source == "libritts_r":
        if rel.startswith(LIBRITTS_TRAIN_PREFIXES):
            return True, "official train-clean-100/360 and train-other-500"
        return False, "LibriTTS-R dev/test split"

    if source == "expresso":
        style = _expresso_style(rel)
        stem = Path(rel).stem
        if style == "singing":
            # The official Expresso split explicitly omits the scarce singing
            # style, so these files are not members of its dev/test sets.
            return True, "singing omitted from official dev/test split"
        if "longform" in Path(rel).parts:
            # Official train/dev/test use different time ranges of the same
            # long recording. A path-only manifest cannot express those crops.
            return False, "longform contains official dev/test time ranges"
        if stem in expresso_splits["dev"] or stem in expresso_splits["test"]:
            return False, "official Expresso dev/test split"
        if stem in expresso_splits["train"]:
            return True, "official Expresso train split"
        return False, "not listed in official Expresso train split"

    # The remaining configured manifests are already training-only corpora or
    # corpora without an official train/dev/test partition used by this setup.
    return True, "parent manifest is training-only or has no held-out split"


def _passes_quality(source: str, rel: str, score: dict[str, Any]) -> tuple[bool, str]:
    if source in FULLY_EXEMPT_SOURCES:
        return True, EXEMPT_RULE
    if source == "expresso" and _expresso_style(rel) in EXPRESSO_EXEMPT_STYLES:
        return True, EXEMPT_RULE
    if source in MINORITY_SOURCES:
        return score["OVRL"] >= 2.0, MINORITY_RULE
    keep = (
        score["OVRL"] >= 2.5
        and score["SIG"] >= 3.0
        and score["BAK"] >= 3.0
    )
    return keep, REGULAR_RULE


def _needs_technical_audit(source: str, rel: str) -> bool:
    return source in FULLY_EXEMPT_SOURCES or (
        source == "expresso"
        and _expresso_style(rel) in EXPRESSO_EXEMPT_STYLES
    )


def _technical_check(job: tuple[str, str, str]) -> dict[str, Any]:
    """Read one waveform fully and apply conservative integrity checks."""

    import numpy as np
    import soundfile as sf

    source, rel, filename = job
    result: dict[str, Any] = {
        "source": source,
        "utt_id": rel,
        "filename": filename,
        "passed": False,
        "reasons": [],
    }
    reasons: list[str] = result["reasons"]
    try:
        audio, sample_rate = sf.read(
            filename, dtype="float32", always_2d=True
        )
    except Exception as exc:  # noqa: BLE001 - audit records decode failures
        reasons.append(f"decode_error:{type(exc).__name__}")
        return result

    frames, channels = audio.shape
    duration = frames / float(sample_rate) if sample_rate > 0 else 0.0
    finite = bool(np.isfinite(audio).all())
    result.update(
        {
            "sample_rate": int(sample_rate),
            "channels": int(channels),
            "frames": int(frames),
            "duration_sec": float(duration),
            "finite": finite,
        }
    )
    if frames == 0 or sample_rate <= 0:
        reasons.append("empty_or_invalid_sample_rate")
        return result
    if not finite:
        reasons.append("non_finite_samples")
        return result

    values = audio.astype(np.float64, copy=False)
    dc_offset = float(values.mean())
    centered_rms = float(np.sqrt(np.mean((values - dc_offset) ** 2)))
    rms_dbfs = 20.0 * math.log10(max(centered_rms, 1e-12))
    peak = float(np.max(np.abs(values)))
    clipped_fraction = float(np.mean(np.abs(values) >= 0.999))
    result.update(
        {
            "peak_abs": peak,
            "centered_rms_dbfs": rms_dbfs,
            "clipped_fraction": clipped_fraction,
            "dc_offset": dc_offset,
        }
    )

    if duration < TECH_MIN_DURATION_SEC:
        reasons.append("too_short")
    if duration > TECH_MAX_DURATION_SEC:
        reasons.append("too_long")
    if rms_dbfs < TECH_MIN_CENTERED_RMS_DBFS:
        reasons.append("near_silence")
    if clipped_fraction > TECH_MAX_CLIPPED_FRACTION:
        reasons.append("severe_clipping")
    if abs(dc_offset) > TECH_MAX_ABS_DC_OFFSET:
        reasons.append("large_dc_offset")
    result["passed"] = not reasons
    return result


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp.replace(path)


def _build_one(
    spec: dict[str, Any],
    *,
    data_config: Path,
    scores_dir: Path,
    out_dir: Path,
    expresso_splits: dict[str, set[str]],
    technical_workers: int,
    technical_audit_path: Path,
) -> dict[str, Any]:
    source = str(spec["name"])
    parent_path = Path(str(spec["filelist"]))
    if not parent_path.is_absolute():
        parent_path = REPO_ROOT / parent_path
    parent = load_filelist_manifest(parent_path)
    scores_path = scores_dir / source / "dnsmos.csv"
    scores = _load_scores(scores_path)

    parent_files = [rel.replace("\\", "/") for rel in parent.files]
    missing_scores = [rel for rel in parent_files if rel not in scores]
    if missing_scores:
        sample = ", ".join(missing_scores[:3])
        raise ValueError(
            f"{source}: {len(missing_scores)} parent entries have no DNSMOS score; "
            f"examples: {sample}"
        )

    kept: list[str] = []
    kept_hours = 0.0
    dropped_non_train = 0
    dropped_quality = 0
    dropped_technical = 0
    split_reasons: defaultdict[str, int] = defaultdict(int)
    quality_rules: defaultdict[str, dict[str, int]] = defaultdict(
        lambda: {"eligible": 0, "passed": 0, "dropped": 0}
    )
    technical_reasons: defaultdict[str, int] = defaultdict(int)

    # Only atypical speech that is exempt from DNSMOS filtering needs a full
    # waveform audit. Regular files were already decoded during DNSMOS and are
    # guarded by the DNSMOS gate.
    technical_jobs: list[tuple[str, str, str]] = []
    for rel in parent_files:
        eligible, _ = _is_train_eligible(source, rel, expresso_splits)
        if eligible and _needs_technical_audit(source, rel):
            technical_jobs.append((source, rel, str(parent.root / rel)))
    technical_results: dict[str, dict[str, Any]] = {}
    if technical_jobs:
        with ThreadPoolExecutor(max_workers=max(1, technical_workers)) as pool:
            for result in pool.map(_technical_check, technical_jobs):
                technical_results[str(result["utt_id"])] = result
        with technical_audit_path.open("a", encoding="utf-8") as handle:
            for rel in sorted(technical_results):
                handle.write(
                    json.dumps(technical_results[rel], ensure_ascii=False) + "\n"
                )

    for rel in parent_files:
        eligible, split_reason = _is_train_eligible(
            source, rel, expresso_splits
        )
        split_reasons[split_reason] += 1
        if not eligible:
            dropped_non_train += 1
            continue

        score = scores[rel]
        keep, rule = _passes_quality(source, rel, score)
        quality_rules[rule]["eligible"] += 1
        if not keep:
            quality_rules[rule]["dropped"] += 1
            dropped_quality += 1
            continue
        quality_rules[rule]["passed"] += 1

        if _needs_technical_audit(source, rel):
            technical = technical_results[rel]
            if not technical["passed"]:
                dropped_technical += 1
                for reason in technical["reasons"]:
                    technical_reasons[str(reason)] += 1
                continue

        kept.append(rel)
        kept_hours += score["len_in_sec"] / 3600.0

    train_eligible = len(parent_files) - dropped_non_train
    payload = {
        "name": f"{source}_dnsmos_filtered_train",
        "root": str(parent.root),
        "num_files": len(kept),
        "duration_hours": round(kept_hours, 6),
        "duration_hours_source": "sum of DNSMOS len_in_sec for kept utterances",
        "created_at": _utc_now(),
        "filter": {
            "data_config": str(data_config),
            "parent_manifest": str(parent_path),
            "scores_csv": str(scores_path),
            "parent_num_files": len(parent_files),
            "train_eligible_before_quality_filter": train_eligible,
            "dropped_non_train": dropped_non_train,
            "dropped_quality": dropped_quality,
            "technical_audited": len(technical_jobs),
            "dropped_technical": dropped_technical,
            "technical_failure_reasons": dict(technical_reasons),
            "kept": len(kept),
            "split_reasons": dict(split_reasons),
            "quality_rules": dict(quality_rules),
        },
        "files": kept,
    }
    _write_json(out_dir / f"{source}.json", payload)
    return {
        "source": source,
        "parent": len(parent_files),
        "train_eligible": train_eligible,
        "dropped_non_train": dropped_non_train,
        "dropped_quality": dropped_quality,
        "technical_audited": len(technical_jobs),
        "dropped_technical": dropped_technical,
        "technical_failure_reasons": dict(technical_reasons),
        "kept": len(kept),
        "duration_hours": round(kept_hours, 6),
        "quality_rules": dict(quality_rules),
        "split_reasons": dict(split_reasons),
    }


def _write_readme(
    path: Path,
    *,
    data_config: Path,
    scores_dir: Path,
    rows: list[dict[str, Any]],
) -> None:
    parent = sum(row["parent"] for row in rows)
    eligible = sum(row["train_eligible"] for row in rows)
    kept = sum(row["kept"] for row in rows)
    hours = sum(row["duration_hours"] for row in rows)

    lines = [
        "# DNSMOS-filtered train-only clean speech manifests",
        "",
        "These manifests are generated by",
        "`scripts/build_dnsmos_filtered_manifests.py` from:",
        "",
        f"- data config: `{data_config}`",
        f"- DNSMOS scores: `{scores_dir}/<source>/dnsmos.csv`",
        "",
        "The original manifests are not modified.",
        "",
        "## Quality rules",
        "",
        "- Regular speech: keep `OVRL >= 2.5 AND SIG >= 3.0 AND BAK >= 3.0`.",
        "- SeniorTalk and EARS: keep `OVRL >= 2.0` to preserve scarce domain diversity.",
        "- Expresso `whisper`, `singing`, and `laughing`: keep without a DNSMOS gate.",
        "- DNS Emotional and DNS VocalSet: keep without a DNSMOS gate.",
        "- Other Expresso styles use the regular-speech rule.",
        "",
        "## Technical integrity checks",
        "",
        "DNSMOS-exempt atypical speech is fully decoded and retained only when all",
        "of these conservative checks pass:",
        "",
        f"- duration is between {TECH_MIN_DURATION_SEC:g} and {TECH_MAX_DURATION_SEC:g} seconds;",
        "- every waveform sample is finite;",
        f"- centered RMS is at least {TECH_MIN_CENTERED_RMS_DBFS:g} dBFS;",
        f"- fraction of samples with `abs(x) >= 0.999` is at most {TECH_MAX_CLIPPED_FRACTION:.1%};",
        f"- absolute DC offset is at most {TECH_MAX_ABS_DC_OFFSET:g}.",
        "",
        "Per-file measurements and failure reasons are in `technical_audit.jsonl`.",
        "Regular speech was already fully decoded by DNSMOS and is quality-gated",
        "by OVRL/SIG/BAK, so it is not redundantly decoded by this audit.",
        "",
        "## Train-only policy",
        "",
        "- LibriTTS-R: only `train-clean-100`, `train-clean-360`, and",
        "  `train-other-500`; all dev/test entries are excluded.",
        "- Expresso: base-read files must be listed in official `splits/train.txt`.",
        "  Singing is retained because the official split explicitly omits it.",
        "  Eight default/narration longform files are excluded because train/dev/test",
        "  are time ranges within the same files and a path-only manifest cannot crop them.",
        "- MLS manifests already point to `train`; AISHELL-3 points to `train/wav`;",
        "  SeniorTalk/EARS point to `simulation_train/clean`.",
        "- Other configured corpora have no held-out partition in the manifests used here.",
        "",
        "## Result",
        "",
        f"Parent entries: **{parent:,}**  ",
        f"Train-eligible before DNSMOS filtering: **{eligible:,}**  ",
        f"Kept: **{kept:,}** utterances / **{hours:,.1f} h**",
        "",
        "| source | parent | train eligible | non-train removed | DNSMOS removed | tech audited | tech removed | kept | kept hours |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['source']} | {row['parent']:,} | "
            f"{row['train_eligible']:,} | {row['dropped_non_train']:,} | "
            f"{row['dropped_quality']:,} | {row['technical_audited']:,} | "
            f"{row['dropped_technical']:,} | {row['kept']:,} | "
            f"{row['duration_hours']:,.1f} |"
        )
    lines.extend(
        [
            "",
            "Regenerate:",
            "",
            "```bash",
            "docker run --rm -w /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr \\",
            "  docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:v1.4 \\",
            "  python scripts/build_dnsmos_filtered_manifests.py --overwrite",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    data_config = args.data_config.expanduser().resolve()
    scores_dir = args.scores_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    split_dir = args.expresso_splits_dir.expanduser().resolve()

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{out_dir} is not empty; pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    technical_audit_path = out_dir / "technical_audit.jsonl"
    technical_audit_path.unlink(missing_ok=True)

    expresso_splits = {
        split: _load_split_ids(split_dir / f"{split}.txt")
        for split in ("train", "dev", "test")
    }
    specs = _load_clean_specs(data_config)
    rows = []
    for spec in specs:
        row = _build_one(
            spec,
            data_config=data_config,
            scores_dir=scores_dir,
            out_dir=out_dir,
            expresso_splits=expresso_splits,
            technical_workers=max(1, int(args.technical_workers)),
            technical_audit_path=technical_audit_path,
        )
        rows.append(row)
        print(
            f"{row['source']}: parent={row['parent']} "
            f"train={row['train_eligible']} kept={row['kept']} "
            f"hours={row['duration_hours']:.3f}",
            flush=True,
        )

    summary = {
        "created_at": _utc_now(),
        "data_config": str(data_config),
        "scores_dir": str(scores_dir),
        "rules": {
            "regular": REGULAR_RULE,
            "minority_sources": sorted(MINORITY_SOURCES),
            "minority": MINORITY_RULE,
            "fully_exempt_sources": sorted(FULLY_EXEMPT_SOURCES),
            "expresso_exempt_styles": sorted(EXPRESSO_EXEMPT_STYLES),
            "technical_integrity": {
                "scope": "DNSMOS-exempt atypical speech",
                "min_duration_sec": TECH_MIN_DURATION_SEC,
                "max_duration_sec": TECH_MAX_DURATION_SEC,
                "min_centered_rms_dbfs": TECH_MIN_CENTERED_RMS_DBFS,
                "max_clipped_fraction": TECH_MAX_CLIPPED_FRACTION,
                "max_abs_dc_offset": TECH_MAX_ABS_DC_OFFSET,
            },
        },
        "total_parent_files": sum(row["parent"] for row in rows),
        "total_train_eligible": sum(row["train_eligible"] for row in rows),
        "total_dropped_non_train": sum(row["dropped_non_train"] for row in rows),
        "total_dropped_quality": sum(row["dropped_quality"] for row in rows),
        "total_technical_audited": sum(
            row["technical_audited"] for row in rows
        ),
        "total_dropped_technical": sum(
            row["dropped_technical"] for row in rows
        ),
        "total_kept": sum(row["kept"] for row in rows),
        "total_kept_duration_hours": round(
            sum(row["duration_hours"] for row in rows), 6
        ),
        "sources": rows,
    }
    _write_json(out_dir / "summary.json", summary)
    _write_readme(
        out_dir / "README.md",
        data_config=data_config,
        scores_dir=scores_dir,
        rows=rows,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
