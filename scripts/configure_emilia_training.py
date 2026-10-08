#!/usr/bin/env python3
"""Create SenSE data inventories only after extraction and audio audits pass."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
from pathlib import Path

import yaml


def audit_baseline_sources(root: Path, dream: Path):
    config_path = dream / "configs/data/en_zh_mls_612_v2.yaml"
    config = yaml.safe_load(config_path.read_text())

    def audit(spec, group):
        manifest_path = dream / spec["filelist"]
        manifest = json.loads(manifest_path.read_text())
        base = Path(manifest["root"])
        missing, empty = [], []
        for relative in manifest["files"]:
            try:
                if (base / relative).stat().st_size == 0:
                    empty.append(relative)
            except FileNotFoundError:
                missing.append(relative)
        result = {
            "name": spec["name"],
            "group": group,
            "manifest": str(manifest_path),
            "root": str(base),
            "count": len(manifest["files"]),
            "missing": len(missing),
            "missing_examples": missing[:10],
            "empty_files": len(empty),
            "duration_hours": spec.get("duration_hours", manifest.get("duration_hours")),
        }
        if group != "clean_sources" and not missing and not empty:
            destination = root / "prepared/manifests/assets"
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(manifest_path, destination / manifest_path.name)
        print(json.dumps(result), flush=True)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        jobs = [
            pool.submit(audit, spec, group)
            for group in ["clean_sources", "noise_sources", "rir_sources"]
            for spec in config[group]
        ]
        results = [job.result() for job in jobs]
    destination = root / "prepared/audit/baseline_source_inventory.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"source_config": str(config_path), "sources": results}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dream-gsr-root", type=Path, required=True)
    parser.add_argument("--audit-sources-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.audit_sources_only:
        audit_baseline_sources(root, args.dream_gsr_root.resolve())
        return
    prepared = root / "prepared"
    metadata = json.loads((prepared / "audit/metadata_audit.json").read_text())
    audio = json.loads((prepared / "audit/audio_audit.json").read_text())
    extraction = json.loads((root / "_prepare/extraction.json").read_text())
    sources = json.loads((prepared / "audit/baseline_source_inventory.json").read_text())
    for report in [metadata, audio, extraction]:
        if report["status"] != "ok":
            raise RuntimeError("Dataset audits have not passed")
    baseline = yaml.safe_load((args.dream_gsr_root / "configs/data/en_zh_mls_612_v2.yaml").read_text())
    for source in sources["sources"]:
        if source["group"] in {"noise_sources", "rir_sources"} and (source["missing"] or source["empty_files"]):
            raise RuntimeError(f"Required degradation source is incomplete: {source['name']}")

    def assets(group, names=None):
        return [
            {**spec, "filelist": str(prepared / "manifests/assets" / Path(spec["filelist"]).name)}
            for spec in baseline[group]
            if names is None or spec["name"] in names
        ]

    for label, languages in [("en_zh", ["EN", "ZH"]), ("all_languages", sorted(metadata["languages"]))]:
        clean = []
        clean24k = []
        for language in languages:
            name = f"emilia_{language.lower()}"
            record = metadata["languages"][language]
            common = {"name": name, "type": "filelist", "language": language.lower()}
            clean.append(
                {
                    **common,
                    "filelist": str(prepared / "manifests" / f"{name}.json"),
                    "weight": record["records"],
                    "duration_hours": audio["languages"][language].get("duration_index_hours", record["hours"]),
                }
            )
            eligible = audio["languages"][language]
            # Separate actual source rates, so the existing CFM loader can skip
            # rescanning millions of headers without declaring an inaccurate rate.
            for rate, count in sorted(eligible["sample_rates"].items(), key=lambda item: int(item[0])):
                if int(rate) < 24_000:
                    continue
                manifest = prepared / "manifests" / f"{name}_sr{rate}.json"
                clean24k.append(
                    {
                        **common,
                        "name": f"{name}_sr{rate}",
                        "filelist": str(manifest),
                        "weight": count,
                        "original_sample_rate": int(rate),
                    }
                )
        inventories = {
            f"emilia_{label}.yaml": {
                "samples_per_epoch": 1_000_000,
                "clean_sources": clean,
                "noise_sources": assets("noise_sources"),
                "rir_sources": assets("rir_sources"),
            },
            f"emilia_{label}_24k.yaml": {
                "samples_per_epoch": 100_000,
                "clean_sources": clean24k,
                "noise_sources": assets("noise_sources", {"dns_noise", "demand_48k"}),
                "rir_sources": assets("rir_sources"),
            },
        }
        for filename, config in inventories.items():
            header = "# Generated from validated Emilia transport data.\n# Clean sampling weights follow utterance counts; no extra language balancing.\n"
            (prepared / filename).write_text(header + yaml.safe_dump(config, sort_keys=False))
            print(prepared / filename)


if __name__ == "__main__":
    main()
