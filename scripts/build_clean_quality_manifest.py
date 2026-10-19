#!/usr/bin/env python3
"""Build the canonical native-24-kHz clean quality-scoring manifest.

The manifest deliberately keeps source metadata and any already trusted
DNSMOS values.  Missing DNSMOS values are filled by the shard scorer; UTMOS
and NISQA are always recomputed so every final row has the same provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
HOST_ROOT = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu")
DATASET = HOST_ROOT / "CGY_WORK/dataset"
EMILIA = DATASET / "sense_emilia_selected_20261005"
EMILIA_AUDIO = EMILIA / "audio"
EMILIA_MANIFESTS = EMILIA / "prepared/manifests"
OUT_DEFAULT = ROOT / "runs/clean_quality_ge24k_20261016"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def _score_map_csv(path: Path, *, strip_root: str | None = None) -> dict[str, dict[str, float]]:
    """Read an old DNSMOS CSV and key it by a normalized relative path."""

    result: dict[str, dict[str, float]] = {}
    if not path.is_file():
        return result
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            filename = str(row.get("filename", ""))
            if not filename or filename == "Average":
                continue
            p = Path(filename)
            if strip_root:
                marker = f"/{strip_root.strip('/')}/"
                text = filename.replace("\\", "/")
                if marker in text:
                    text = text.split(marker, 1)[1]
                p = Path(text)
            values: dict[str, float] = {}
            for source, target in (("OVRL", "dnsmos_ovrl"), ("SIG", "dnsmos_sig"),
                                   ("BAK", "dnsmos_bak"), ("P808_MOS", "p808")):
                value = row.get(source)
                if value not in (None, ""):
                    try:
                        values[target] = float(value)
                    except ValueError:
                        pass
            if values:
                result[str(p).replace("\\", "/")] = values
    return result


def _add_row(rows: list[dict[str, Any]], *, source: str, language: str, category: str,
             native_sr: int, root: Path, relative: str, duration: float | None = None,
             scores: dict[str, float] | None = None, quality_source: str | None = None,
             check_exists: bool = True) -> None:
    path = (root / relative).resolve()
    if check_exists and not path.is_file():
        raise FileNotFoundError(path)
    row: dict[str, Any] = {
        "uid": f"{source}:{relative}",
        "source": source,
        "language": language,
        "category": category,
        "native_sample_rate": int(native_sr),
        "relative_path": relative.replace("\\", "/"),
        "path": str(path),
    }
    if duration is not None:
        row["duration_seconds"] = float(duration)
    if scores:
        row.update(scores)
        row["dnsmos_source"] = quality_source or "existing_csv"
    rows.append(row)


def _add_json_manifest(rows: list[dict[str, Any]], manifest: Path, *, source: str | None = None,
                       language: str = "und", category: str = "speech", native_sr: int | None = None,
                       scores: dict[str, dict[str, float]] | None = None) -> None:
    data = _read_json(manifest)
    root = Path(data["root"])
    source = source or str(data.get("name", manifest.stem))
    language = str(data.get("language", language))
    category = str(data.get("category", category))
    if native_sr is None:
        native_sr = int(data.get("original_sample_rate", 0) or 0)
    for relative in data["files"]:
        key = str(relative).replace("\\", "/")
        _add_row(rows, source=source, language=language, category=category,
                 native_sr=native_sr, root=root, relative=key,
                 scores=(scores or {}).get(key))


def _build_emilia(rows: list[dict[str, Any]]) -> None:
    # Build one compact SQLite lookup so the 8.5M metadata records do not need
    # to be held in Python memory while recovering their existing DNSMOS.
    db_path = OUT_DEFAULT / "emilia_path_index.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE paths(path TEXT PRIMARY KEY, sr INTEGER)")
    for manifest in sorted(EMILIA_MANIFESTS.glob("emilia_*_sr*.json")):
        data = _read_json(manifest)
        sr = int(manifest.stem.rsplit("sr", 1)[1])
        values = [(str(x).replace("\\", "/"), sr) for x in data["files"]]
        db.executemany("INSERT INTO paths(path,sr) VALUES (?,?)", values)
        db.commit()
    cur = db.cursor()
    seen = 0
    missing = 0
    for metadata in sorted((EMILIA / "prepared/metadata").glob("*.jsonl")):
        language = metadata.stem.lower()
        with metadata.open(encoding="utf-8") as handle:
            for line in handle:
                obj = json.loads(line)
                rel_audio = str(obj["wav"]).replace("\\", "/")
                # Metadata stores paths relative to the language directory;
                # manifests store paths relative to the audio root.
                manifest_rel = f"{metadata.stem}/{rel_audio}"
                found = cur.execute("SELECT sr FROM paths WHERE path=?", (manifest_rel,)).fetchone()
                if found is None:
                    # A few historical metadata files omit the language prefix.
                    found = cur.execute("SELECT sr FROM paths WHERE path=?", (rel_audio,)).fetchone()
                    if found is not None:
                        manifest_rel = rel_audio
                if found is None:
                    missing += 1
                    continue
                scores = {"dnsmos_ovrl": float(obj["dnsmos"])}
                _add_row(
                    rows,
                    source="emilia",
                    language=language,
                    category="in_the_wild_speech",
                    native_sr=int(found[0]),
                    root=EMILIA_AUDIO,
                    relative=manifest_rel,
                    duration=float(obj.get("duration", 0.0) or 0.0),
                    scores=scores,
                    quality_source="emilia_preselected_metadata",
                    check_exists=False,
                )
                seen += 1
    expected = int(cur.execute("SELECT COUNT(*) FROM paths").fetchone()[0])
    db.close()
    db_path.unlink(missing_ok=True)
    if missing or seen != expected:
        raise RuntimeError(f"Emilia metadata join incomplete: seen={seen} expected={expected} missing={missing}")


def _build_e2e_manifest(out: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    _build_emilia(rows)

    # Existing strict OVRL>3.40 clean inventory.  Its retained TSV has the
    # complete per-file DNSMOS values and current absolute roots are in JSON.
    for source in ("libritts_r", "dns_read_speech", "vctk", "expresso"):
        manifest = ROOT / "runs/transfusion_data_final_20261008" / f"{source}.json"
        score_csv = ROOT / "outputs/dnsmos_clean_speech/by_source" / source / "dnsmos.csv"
        score_map = _score_map_csv(score_csv)
        data = _read_json(manifest)
        retained = ROOT / "runs/transfusion_data_final_20261008" / f"{source}.retained.tsv"
        tsv_scores: dict[str, dict[str, float]] = {}
        if retained.is_file():
            with retained.open(encoding="utf-8", newline="") as handle:
                for item in csv.DictReader(handle, delimiter="\t"):
                    tsv_scores[item["relative_path"]] = {"dnsmos_ovrl": float(item["OVRL"])}
        merged_scores = {**score_map, **tsv_scores}
        for relative in data["files"]:
            relative = str(relative).replace("\\", "/")
            scores = merged_scores.get(relative)
            _add_row(
                rows,
                source=source,
                language=str(data.get("language", "en")),
                category=str(data.get("category", "speech")),
                native_sr=int(data.get("original_sample_rate", 0)),
                root=Path(data["root"]),
                relative=relative,
                scores=scores,
                quality_source="retained_inventory" if scores else None,
                check_exists=False,
            )

    # AISHELL-3 and the two DNS5 clean subsets already have old DNSMOS CSVs.
    for source, manifest_name, language, category, sr, csv_source in (
        ("aishell3", "aishell3.json", "zh", "read_speech", 44100, "aishell3"),
        ("dns_emotional", "dns_emotional.json", "en", "emotional_speech", 48000, "dns_emotional"),
        ("dns_vocalset", "dns_vocalset.json", "und", "singing_and_vocalization", 48000, "dns_vocalset"),
    ):
        manifest = ROOT / "configs/manifests" / manifest_name
        data = _read_json(manifest)
        scores = _score_map_csv(ROOT / "outputs/dnsmos_clean_speech/by_source" / csv_source / "dnsmos.csv")
        for relative in data["files"]:
            relative = str(relative).replace("\\", "/")
            _add_row(rows, source=source, language=language, category=category, native_sr=sr,
                     root=Path(data["root"]), relative=relative, scores=scores.get(relative),
                     quality_source="existing_csv" if scores.get(relative) else None,
                     check_exists=False)

    # Common Voice's ASR manifest is train-only and contains 48-kHz MP3s.
    cv_manifest = ROOT / "configs/asr_manifests/common_voice_en.jsonl"
    with cv_manifest.open(encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            _add_row(rows, source="common_voice_en", language="en", category="crowdsourced_speech",
                     native_sr=48000, root=Path("/"), relative=str(Path(obj["path"]).resolve()),
                     duration=float(obj.get("duration", 0.0) or 0.0), check_exists=False)
            rows[-1]["relative_path"] = str(obj.get("relative_path", ""))

    # EARS is mixed-rate.  The file-id mapping is authoritative; retain only
    # the 24/32/44.1-kHz subset for this manifest.
    ears = _read_json(ROOT / "configs/manifests/urgent26_ears.json")
    urgent_root = Path(ears["root"])
    dataset_root = urgent_root.parents[1]
    fs_map = {line.split()[0]: int(line.split()[1]) for line in open(dataset_root / "data/train_simulation/utt2fs", encoding="utf-8")}
    length_map = {line.split()[0]: int(line.split()[1]) for line in open(dataset_root / "data/train_simulation/speech_length.scp", encoding="utf-8")}
    ears_scores = _score_map_csv(ROOT / "outputs/dnsmos_clean_speech/by_source/urgent26_ears/dnsmos.csv")
    for relative in ears["files"]:
        relative = str(relative).replace("\\", "/")
        uid = Path(relative).stem
        sr = fs_map[uid]
        if sr < 24000:
            continue
        _add_row(rows, source="urgent26_ears", language="en", category="mixed_source_speech",
                 native_sr=sr, root=urgent_root, relative=relative,
                 duration=length_map[uid] / sr, scores=ears_scores.get(relative),
                 quality_source="existing_csv" if ears_scores.get(relative) else None,
                 check_exists=False)

    # Stable de-duplication protects against accidental overlap between source
    # manifests while preserving the source-specific rows for auditability.
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        if row["uid"] in seen:
            continue
        seen.add(row["uid"])
        unique.append(row)
    return unique


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--num-shards", type=int, default=20)
    args = parser.parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be positive")
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = _build_e2e_manifest(out)
    rows.sort(key=lambda x: x["uid"])
    manifest = out / "manifest.jsonl"
    _write_jsonl(manifest, rows)
    shard_dir = out / "shards"
    shard_dir.mkdir(exist_ok=True)
    handles = [
        (shard_dir / f"shard_{i:05d}.jsonl").open("w", encoding="utf-8")
        for i in range(args.num_shards)
    ]
    counts = Counter()
    missing_dns = Counter()
    try:
        for index, row in enumerate(rows):
            shard = index % args.num_shards
            handles[shard].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[shard] += 1
            if "dnsmos_ovrl" not in row:
                missing_dns[row["source"]] += 1
    finally:
        for handle in handles:
            handle.close()
    summary = {
        "manifest": str(manifest),
        "shard_dir": str(shard_dir),
        "num_shards": args.num_shards,
        "total_files": len(rows),
        "missing_dnsmos_ovrl": dict(missing_dns),
        "by_source": {},
        "by_native_sample_rate": {},
    }
    by_source: dict[str, dict[str, float]] = defaultdict(lambda: {"files": 0, "hours": 0.0})
    by_sr: dict[str, dict[str, float]] = defaultdict(lambda: {"files": 0, "hours": 0.0})
    for row in rows:
        duration = float(row.get("duration_seconds", 0.0) or 0.0)
        src = by_source[row["source"]]
        src["files"] += 1
        src["hours"] += duration / 3600.0
        sr = by_sr[str(row["native_sample_rate"])]
        sr["files"] += 1
        sr["hours"] += duration / 3600.0
    summary["by_source"] = by_source
    summary["by_native_sample_rate"] = by_sr
    summary["shard_counts"] = dict(counts)
    (out / "manifest_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
