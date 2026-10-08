#!/usr/bin/env python3
"""Build reusable file manifests for the migrated SenSE CFM corpora."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import subprocess

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs/sense_cfm_ascend/data_clean24k.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "runs/sense_cfm_data_index"
SOURCE_GROUPS = ("clean_sources", "noise_sources", "rir_sources")


def _scan(pattern: str, base: Path) -> list[Path]:
    path = Path(pattern).expanduser()
    path = path if path.is_absolute() else base / path
    parts = path.parts
    wildcard_index = next(
        (index for index, part in enumerate(parts) if any(char in part for char in "*?[")),
        None,
    )
    if wildcard_index is None:
        return [path] if path.is_file() else []

    scan_root = Path(*parts[:wildcard_index])
    wildcard_parts = parts[wildcard_index:]
    if len(wildcard_parts) == 1:
        recursive = False
        filename_pattern = wildcard_parts[0]
    elif len(wildcard_parts) == 2 and wildcard_parts[0] == "**":
        recursive = True
        filename_pattern = wildcard_parts[1]
    else:
        raise ValueError(f"Unsupported corpus glob: {pattern}")

    if not scan_root.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {scan_root}")
    matches: list[Path] = []
    if recursive:
        result = subprocess.run(
            ["find", str(scan_root), "-type", "f", "-name", filename_pattern, "-print0"],
            check=True,
            stdout=subprocess.PIPE,
        )
        matches.extend(
            Path(value.decode("utf-8"))
            for value in result.stdout.split(b"\0")
            if value
        )
    else:
        matches.extend(
            item
            for item in sorted(scan_root.iterdir())
            if item.is_file() and fnmatch.fnmatchcase(item.name, filename_pattern)
        )
    return matches


def build(config_path: Path, output_dir: Path) -> Path:
    config_path = config_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    indexed_config = output_dir / "data_clean24k_indexed.yaml"
    metadata_path = output_dir / "index_meta.json"
    if indexed_config.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("source_config_sha256") == digest:
            print(f"CFM_DATA_INDEX_REUSED config={indexed_config}", flush=True)
            return indexed_config

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root_value = Path(str(config["root"])).expanduser()
    root = (root_value if root_value.is_absolute() else config_path.parent / root_value).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    for group in SOURCE_GROUPS:
        for source in config.get(group, []):
            print(
                f"CFM_DATA_INDEX_SCAN group={group} name={source['name']}",
                flush=True,
            )
            files = sorted(
                {
                    path
                    for pattern in source.get("paths", [])
                    for path in _scan(str(pattern), root)
                }
            )
            if not files:
                raise RuntimeError(f"No files found for CFM source {source['name']!r}")
            relative_files = [str(path.relative_to(root)) for path in files]
            manifest_path = output_dir / f"{group}_{source['name']}.json"
            payload = {"root": str(root), "files": relative_files}
            temp_path = manifest_path.with_suffix(".json.tmp")
            temp_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            os.replace(temp_path, manifest_path)
            source["filelist"] = str(manifest_path)
            counts[f"{group}.{source['name']}"] = len(files)
            print(
                f"CFM_DATA_INDEX_SOURCE group={group} name={source['name']} files={len(files)}",
                flush=True,
            )

    config_temp = indexed_config.with_suffix(".yaml.tmp")
    config_temp.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    os.replace(config_temp, indexed_config)
    metadata = {
        "source_config": str(config_path),
        "source_config_sha256": digest,
        "indexed_config": str(indexed_config),
        "counts": counts,
    }
    metadata_temp = metadata_path.with_suffix(".json.tmp")
    metadata_temp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    os.replace(metadata_temp, metadata_path)
    print(f"CFM_DATA_INDEX_READY config={indexed_config}", flush=True)
    return indexed_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.config, args.output_dir)


if __name__ == "__main__":
    main()
