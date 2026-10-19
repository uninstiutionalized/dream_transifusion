#!/usr/bin/env python3
"""Stream the native >=24-kHz clean inventory into metric-scoring shards.

This builder never materializes the 9.8M-row inventory in Python memory.  The
Emilia metadata join is performed in SQLite and rows are streamed directly to
the canonical manifest and 20 shard files.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HOST = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu")
DATASET = HOST / "CGY_WORK/dataset"
EMILIA = DATASET / "sense_emilia_selected_20261005"
OUT_DEFAULT = ROOT / "runs/clean_quality_ge24k_20261016"


class Writer:
    def __init__(self, out: Path, n_shards: int) -> None:
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        # Large buffers matter for the 9.8M-row inventory; in particular do
        # not make one NFS write syscall per JSON line.
        self.manifest = (out / "manifest.jsonl").open("w", encoding="utf-8", buffering=1024 * 1024)
        shard_dir = out / "shards"
        shard_dir.mkdir(exist_ok=True)
        self.shards = [
            (shard_dir / f"shard_{i:05d}.jsonl").open("w", encoding="utf-8", buffering=1024 * 1024)
            for i in range(n_shards)
        ]
        self.n_shards = n_shards
        self.count = 0
        self.by_source: dict[str, dict[str, float]] = defaultdict(lambda: {"files": 0, "hours": 0.0})
        self.by_sr: dict[str, dict[str, float]] = defaultdict(lambda: {"files": 0, "hours": 0.0})
        self.missing_dns = Counter()

    def emit(self, row: dict[str, Any]) -> None:
        line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        self.manifest.write(line)
        self.shards[self.count % self.n_shards].write(line)
        self.count += 1
        duration = float(row.get("duration_seconds", 0.0) or 0.0)
        src = self.by_source[row["source"]]
        src["files"] += 1
        src["hours"] += duration / 3600.0
        sr = self.by_sr[str(row["native_sample_rate"])]
        sr["files"] += 1
        sr["hours"] += duration / 3600.0
        if "dnsmos_ovrl" not in row:
            self.missing_dns[row["source"]] += 1

    def close(self) -> None:
        self.manifest.close()
        for handle in self.shards:
            handle.close()


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def score_csv(path: Path) -> dict[str, dict[str, float]]:
    """Key prior DNSMOS results by utt_id, which is stable across mounts."""
    result: dict[str, dict[str, float]] = {}
    if not path.is_file():
        return result
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row.get("utt_id") or Path(row.get("filename", "")).name
            if not key or key == "Average":
                continue
            values: dict[str, float] = {}
            for field, out_name in (("OVRL", "dnsmos_ovrl"), ("SIG", "dnsmos_sig"),
                                    ("BAK", "dnsmos_bak"), ("P808_MOS", "p808")):
                value = row.get(field)
                if value not in (None, ""):
                    try:
                        values[out_name] = float(value)
                    except ValueError:
                        pass
            if row.get("len_in_sec") not in (None, ""):
                try:
                    values["duration_seconds"] = float(row["len_in_sec"])
                except ValueError:
                    pass
            if values:
                result[str(key).replace("\\", "/")] = values
    return result


def make_row(*, source: str, language: str, category: str, sr: int, root: Path,
             relative: str, duration: float | None = None,
             scores: dict[str, float] | None = None, score_source: str | None = None) -> dict[str, Any]:
    # All configured roots are absolute.  ``Path.resolve()`` calls lstat for
    # every file and turns this streaming pass into millions of NFS round
    # trips; joining strings preserves the intended canonical path without
    # touching the audio files.
    path = root / relative
    row: dict[str, Any] = {
        "uid": f"{source}:{relative}",
        "source": source,
        "language": language,
        "category": category,
        "native_sample_rate": int(sr),
        "relative_path": relative.replace("\\", "/"),
        "path": str(path),
    }
    if duration is not None:
        row["duration_seconds"] = float(duration)
    if scores:
        row.update(scores)
        row["dnsmos_source"] = score_source or "existing"
    return row


def build_emilia(writer: Writer, out: Path) -> None:
    db_path = out / "emilia_join.sqlite"
    if db_path.exists():
        db_path.unlink()
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA temp_store=MEMORY")
    # The interrupted first inventory pass leaves a complete 8.5M-row path
    # index.  Reuse it through SQLite ATTACH when available; rebuilding the
    # same NFS-heavy index would add many minutes before metadata can stream.
    existing_index = out / "emilia_path_index.sqlite"
    use_existing_paths = existing_index.is_file()
    if use_existing_paths:
        db.execute("ATTACH DATABASE ? AS path_index", (str(existing_index),))
        path_table = "path_index.paths"
    else:
        db.execute("CREATE TABLE paths(path TEXT PRIMARY KEY, sr INTEGER)")
        path_table = "paths"
        manifests = EMILIA / "prepared/manifests"
        for manifest in sorted(manifests.glob("emilia_*_sr*.json")):
            data = read_json(manifest)
            sr = int(manifest.stem.rsplit("sr", 1)[1])
            db.executemany("INSERT INTO paths(path,sr) VALUES (?,?)",
                           ((str(x).replace("\\", "/"), sr) for x in data["files"]))
            db.commit()
    db.execute("CREATE TABLE metadata(path TEXT, lang TEXT, dnsmos REAL, duration REAL)")
    batch: list[tuple[str, str, float, float]] = []
    for metadata in sorted((EMILIA / "prepared/metadata").glob("*.jsonl")):
        lang = metadata.stem.lower()
        with metadata.open(encoding="utf-8") as handle:
            for line in handle:
                obj = json.loads(line)
                relative_audio = str(obj["wav"]).replace("\\", "/")
                metadata_path = f"{metadata.stem}/{relative_audio}"
                batch.append((metadata_path, lang, float(obj["dnsmos"]),
                              float(obj.get("duration", 0.0) or 0.0)))
                if len(batch) >= 10000:
                    db.executemany("INSERT INTO metadata VALUES (?,?,?,?)", batch)
                    batch.clear()
        if batch:
            db.executemany("INSERT INTO metadata VALUES (?,?,?,?)", batch)
            batch.clear()
        db.commit()
    db.execute("CREATE INDEX metadata_path_idx ON metadata(path)")
    db.commit()
    query = (f"SELECT m.path,m.lang,m.dnsmos,m.duration,p.sr FROM metadata m "
             f"JOIN {path_table} p ON p.path=m.path ORDER BY m.rowid")
    seen = 0
    for path, lang, dnsmos, duration, sr in db.execute(query):
        writer.emit(make_row(source="emilia", language=lang, category="in_the_wild_speech",
                             sr=int(sr), root=EMILIA / "audio", relative=path,
                             duration=duration, scores={"dnsmos_ovrl": float(dnsmos)},
                             score_source="emilia_preselected_metadata"))
        seen += 1
    expected = int(db.execute(f"SELECT COUNT(*) FROM {path_table}").fetchone()[0])
    db.close()
    db_path.unlink(missing_ok=True)
    if seen != expected:
        raise RuntimeError(f"Emilia join incomplete: {seen} rows emitted, expected {expected}")


def build_small_sources(writer: Writer) -> None:
    # Strictly filtered old clean inventory.
    for source in ("libritts_r", "dns_read_speech", "vctk", "expresso"):
        data = read_json(ROOT / "runs/transfusion_data_final_20261008" / f"{source}.json")
        scores: dict[str, dict[str, float]] = {}
        retained = ROOT / "runs/transfusion_data_final_20261008" / f"{source}.retained.tsv"
        if retained.is_file():
            with retained.open(encoding="utf-8", newline="") as handle:
                for item in csv.DictReader(handle, delimiter="\t"):
                    scores[item["relative_path"].replace("\\", "/")] = {
                        "dnsmos_ovrl": float(item["OVRL"]),
                        "duration_seconds": float(item.get("duration_seconds", 0.0) or 0.0),
                        "native_sample_rate": int(item.get("sample_rate", 0) or 0),
                    }
        for relative in data["files"]:
            relative = str(relative).replace("\\", "/")
            prior = scores.get(relative, {})
            row_sr = int(prior.get("native_sample_rate", 0) or 0)
            if row_sr < 24000:
                row_sr = {"libritts_r": 24000, "dns_read_speech": 48000,
                          "vctk": 48000, "expresso": 48000}[source]
            writer.emit(make_row(source=source, language=str(data.get("language", "en")),
                                 category=str(data.get("category", "speech")),
                                 sr=row_sr, root=Path(data["root"]), relative=relative,
                                 duration=float(prior.get("duration_seconds", 0.0) or 0.0),
                                 scores=prior, score_source="retained_inventory"))

    for source, manifest_name, lang, category, sr, csv_name in (
        ("aishell3", "aishell3.json", "zh", "read_speech", 44100, "aishell3"),
        ("dns_emotional", "dns_emotional.json", "en", "emotional_speech", 48000, "dns_emotional"),
        ("dns_vocalset", "dns_vocalset.json", "und", "singing_and_vocalization", 48000, "dns_vocalset"),
    ):
        data = read_json(ROOT / "configs/manifests" / manifest_name)
        scores = score_csv(ROOT / "outputs/dnsmos_clean_speech/by_source" / csv_name / "dnsmos.csv")
        for relative in data["files"]:
            relative = str(relative).replace("\\", "/")
            prior = scores.get(relative, {})
            writer.emit(make_row(source=source, language=lang, category=category, sr=sr,
                                 root=Path(data["root"]), relative=relative,
                                 duration=float(prior.get("duration_seconds", 0.0) or 0.0),
                                 scores=prior, score_source="existing_csv"))

    # Common Voice train-only, 48-kHz MP3s.
    with (ROOT / "configs/asr_manifests/common_voice_en.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            # Manifest paths are already absolute; avoid an NFS stat for each
            # of the 1M Common Voice files.
            path = Path(obj["path"])
            writer.emit(make_row(source="common_voice_en", language="en", category="crowdsourced_speech",
                                 sr=48000, root=Path("/"), relative=str(path),
                                 duration=float(obj.get("duration", 0.0) or 0.0)))

    ears = read_json(ROOT / "configs/manifests/urgent26_ears.json")
    urgent_root = Path(ears["root"])
    dataset_root = urgent_root.parents[1]
    fs_map = {line.split()[0]: int(line.split()[1]) for line in open(dataset_root / "data/train_simulation/utt2fs", encoding="utf-8")}
    length_map = {line.split()[0]: int(line.split()[1]) for line in open(dataset_root / "data/train_simulation/speech_length.scp", encoding="utf-8")}
    scores = score_csv(ROOT / "outputs/dnsmos_clean_speech/by_source/urgent26_ears/dnsmos.csv")
    for relative in ears["files"]:
        relative = str(relative).replace("\\", "/")
        uid = Path(relative).stem
        sr = fs_map[uid]
        if sr < 24000:
            continue
        writer.emit(make_row(source="urgent26_ears", language="en", category="mixed_source_speech",
                             sr=sr, root=urgent_root, relative=relative,
                             duration=length_map[uid] / sr, scores=scores.get(relative),
                             score_source="existing_csv"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--num-shards", type=int, default=20)
    args = parser.parse_args()
    out = args.output.expanduser().resolve()
    writer = Writer(out, args.num_shards)
    try:
        build_emilia(writer, out)
        build_small_sources(writer)
    finally:
        writer.close()
    summary = {
        "manifest": str(out / "manifest.jsonl"),
        "shard_dir": str(out / "shards"),
        "num_shards": args.num_shards,
        "total_files": writer.count,
        "missing_dnsmos_ovrl": dict(writer.missing_dns),
        "by_source": writer.by_source,
        "by_native_sample_rate": writer.by_sr,
    }
    (out / "manifest_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
