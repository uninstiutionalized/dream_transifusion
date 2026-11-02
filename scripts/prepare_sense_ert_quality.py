#!/usr/bin/env python3
"""Pack the ERT local subset for SenSE while reusing baseline noise and RIR."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import runpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--baseline-data", type=Path, required=True)
    parser.add_argument("--sense-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    subset, output = args.subset.resolve(), args.output.resolve()
    summary = json.loads((subset / "summary.json").read_text())
    baseline = json.loads(args.baseline_data.read_text())
    helper = runpy.run_path(str(args.sense_root / "scripts/prepare_cfm_paper_data.py"))
    output.mkdir(parents=True, exist_ok=False)
    data = copy.deepcopy(baseline)
    data["clean"] = []
    counts, hours = {}, {}
    for metadata in sorted((subset / "metadata").glob("*.jsonl")):
        durations = {}
        digest = hashlib.sha256()
        with metadata.open("rb") as stream:
            for line in stream:
                digest.update(line)
                row = json.loads(line)
                e = row["ert"]
                if not all(math.isfinite(float(e[k])) and float(e[k]) > v
                           for k, v in summary["thresholds_strict_gt"].items()):
                    raise ValueError(f"Unexpected score in {row['id']}")
                relative = str(Path(row["audio_path"]).relative_to(summary["audio_root"]))
                if relative in durations:
                    raise ValueError(f"Duplicate audio: {relative}")
                durations[relative] = float(row["duration"])
        language_count, language_hours = 0, 0.0
        for manifest in sorted((subset / "filelists").glob(f"{metadata.stem}_sr*.json")):
            source = json.loads(manifest.read_text())
            name = f"emilia_ert_quality_{manifest.stem}"
            descriptor = helper["pack"](output, name, source["root"], source["files"], manifest, durations)
            info = json.loads(Path(descriptor).read_text())
            if info["num_files"] != source["num_files"]:
                raise ValueError(f"Packing changed membership: {manifest}")
            if not math.isclose(info["duration_hours"], source["duration_hours"], abs_tol=1e-6):
                raise ValueError(f"Packing changed duration: {manifest}")
            info.update(duration_source=str(metadata), duration_source_sha256=digest.hexdigest())
            Path(descriptor).write_text(json.dumps(info, indent=2) + "\n")
            data["clean"].append(descriptor)
            language_count += info["num_files"]
            language_hours += info["duration_hours"]
        expected = summary["local_audio"]["selected"][metadata.stem]
        assert language_count == expected["count"] == len(durations)
        assert math.isclose(language_hours, expected["duration_hours"], abs_tol=1e-6)
        counts[metadata.stem], hours[metadata.stem] = language_count, language_hours
        del durations
    assert sum(counts.values()) == summary["local_audio"]["selected"]["all"]["count"]
    assert data["noise"] == baseline["noise"] and data["rir"] == baseline["rir"]
    assets = []
    for role, paths in (("noise", data["noise"]["original"]), ("rir", data["rir"])):
        for path in paths:
            info = json.loads(Path(path).read_text())
            source = json.loads(Path(info["source_manifest"]).read_text())
            assets.append({"role": role, "descriptor": path, "num_files": info["num_files"],
                           "duration_hours": source.get("duration_hours"),
                           "sha256": {key: helper["digest"](info[key])
                                      for key in ("path_bytes", "offsets_u64le")},
                           "descriptor_sha256": helper["digest"](path)})
    data["notes"] = {
        "clean_source": str(subset), "thresholds_strict_gt": summary["thresholds_strict_gt"],
        "clean_sampling": "SenSE duration batches, every utterance once per epoch; no language rebalance",
        "noise_sampling": "Same descriptors and uniform-over-files sampling as baseline",
        "length": "SenSE pipe: reject <0.4 s; crop >30 s online; mono; resample to 24 kHz",
        "baseline_data": str(args.baseline_data.resolve()),
    }
    report = {"clean_files": sum(counts.values()), "clean_duration_hours": math.fsum(hours.values()),
              "by_language": {k: {"count": counts[k], "hours": hours[k]} for k in counts},
              "noise_files": sum(x["num_files"] for x in assets if x["role"] == "noise"),
              "noise_hours": sum(x["duration_hours"] for x in assets if x["role"] == "noise"),
              "rir_files": sum(x["num_files"] for x in assets if x["role"] == "rir"),
              "noise_and_rir_descriptors_identical_to_baseline": True, "assets": assets}
    (output / "data.json").write_text(json.dumps(data, indent=2) + "\n")
    (output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
