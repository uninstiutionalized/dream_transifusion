#!/usr/bin/env python3
"""Validate full URGENT oracle outputs/metrics and compare against Dream S3."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("official_base", "guxiaoyu_emilia_uniform_70k", "sense_emilia_70k")
BASELINES = {
    "official_base": ROOT / "runs/inference_urgent26_nonblind_official_cfm_dream2_20261014",
    "guxiaoyu_emilia_uniform_70k": ROOT / "runs/inference_urgent26_nonblind_cfm_70k_20261014/guxiaoyu_emilia_uniform_70k",
    "sense_emilia_70k": ROOT / "runs/inference_urgent26_nonblind_cfm_70k_20261014/sense_emilia_70k",
}
METRICS = {
    "dnsmos": {"SIG": "SIG", "BAK": "BAK", "OVRL": "OVRL", "P808": "P808_MOS"},
    "utmos": {"UTMOS": "UTMOS"},
    "nisqa": {"NISQA_MOS": "NISQA_MOS", "NISQA_NOISINESS": "NISQA_NOISINESS",
              "NISQA_DISCONTINUITY": "NISQA_DISCONTINUITY", "NISQA_COLORATION": "NISQA_COLORATION",
              "NISQA_LOUDNESS": "NISQA_LOUDNESS"},
}


def scores(directory, ids):
    all_values, means = {}, {}
    for metric, columns in METRICS.items():
        evaluation = directory / "eval_ascend"
        aggregate = json.loads((evaluation / f"_{metric}.json").read_text())
        with (evaluation / f"_{metric}.csv").open() as handle:
            rows = [row for row in csv.DictReader(handle)
                    if Path(row["filename"]).stem.startswith("fileid_")]
        keyed = {Path(row["filename"]).stem: row for row in rows}
        assert len(rows) == len(keyed) == len(ids) and set(keyed) == set(ids), (directory, metric)
        for key, column in columns.items():
            values = np.array([float(keyed[i][column]) for i in ids])
            assert np.isfinite(values).all(), (directory, key)
            mean = float(values.mean())
            assert abs(mean - float(aggregate[key])) < 0.00051, (directory, key, mean, aggregate[key])
            all_values[key] = values
            means[key] = mean
    return means, all_values


def deltas(lhs, rhs):
    result = {}
    for key in lhs:
        diff = lhs[key] - rhs[key]
        result[key] = dict(mean=float(diff.mean()), median=float(np.median(diff)),
                           fraction_lower=float((diff < 0).mean()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs/inference_urgent26_nonblind_cfm_oracle_20261014")
    args = parser.parse_args()
    meta = json.loads((args.root / "inference_meta.json").read_text())
    assert meta["status"] == "completed" and meta["workers"] == 4
    pairs = json.loads((args.root / "pairs.json").read_text())
    ids = sorted(row["id"] for row in pairs)
    assert len(ids) == len(set(ids)) == 1023
    hashes = {i: hashlib.sha256((args.root / f"clean_s3_shard{i}.json").read_bytes()).hexdigest()
              for i in range(4)}
    report = dict(dataset="URGENT 2026 Track1 nonblind", files=1023, inference=meta, results={})
    oracle_arrays = {}
    for name in NAMES:
        directory = args.root / name
        files = {p.stem: p for p in directory.glob("fileid_*.wav")}
        assert set(files) == set(ids), name
        manifests = []
        for shard in range(4):
            summary = json.loads((directory / f"summary_shard{shard}.json").read_text())
            assert summary["failed"] == 0 and summary["clean_s3_sha256"] == hashes[shard]
            for line in (directory / f"manifest_shard{shard}.jsonl").read_text().splitlines():
                record = json.loads(line)
                assert record["clean_s3_sha256"] == hashes[shard]
                manifests.append(record["id"])
        assert len(manifests) == 1023 and set(manifests) == set(ids)
        for key, path in files.items():
            info, base = sf.info(path), sf.info(BASELINES[name] / path.name)
            assert info.samplerate == 24000 and info.channels == 1 and info.subtype == "PCM_16", path
            assert info.frames == base.frames and info.frames > 0, (path, info.frames, base.frames)
        oracle, oracle_values = scores(directory, ids)
        dream, dream_values = scores(BASELINES[name], ids)
        oracle_arrays[name] = oracle_values
        report["results"][name] = dict(oracle=oracle, dream2=dream,
                                      oracle_minus_dream2=deltas(oracle_values, dream_values),
                                      oracle_output=str(directory), dream2_output=str(BASELINES[name]))
    for name in NAMES[1:]:
        report["results"][name]["oracle_minus_official_oracle"] = deltas(
            oracle_arrays[name], oracle_arrays["official_base"])
    (args.root / "comparison_with_dream2.json").write_text(json.dumps(report, indent=2) + "\n")
    print("| CFM | S3 source | SIG | BAK | OVRL | P808 | UTMOS | NISQA |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in NAMES:
        for source in ("dream2", "oracle"):
            row = report["results"][name][source]
            columns = " | ".join(f"{row[k]:.3f}" for k in ("SIG", "BAK", "OVRL", "P808", "UTMOS", "NISQA_MOS"))
            print(f"| {name} | {source} | {columns} |")
    print("Validated: 1023 pairs, identical token caches across CFMs, finite unique scores, "
          "JSON/CSV means, matching Dream/oracle waveform lengths.")


if __name__ == "__main__":
    main()
