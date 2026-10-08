"""Build weighted noise/RIR file pools from data-config source specs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .audio_file_dataset import DEFAULT_AUDIO_EXTS, scan_audio_files
from .audio_degrader import is_probable_rir_file
from .filelist_manifest import load_filelist_manifest
from .weighted_file_pool import WeightedFilePool


def _paths_from_filelist(spec: dict[str, Any]) -> list[Path]:
    manifest = load_filelist_manifest(spec["filelist"])
    manifest.validate_sample_paths(spec["filelist"])
    return [manifest.resolve(i) for i in range(len(manifest))]


def _paths_from_files(spec: dict[str, Any]) -> list[Path]:
    return scan_audio_files(spec["paths"], exts=spec.get("exts", DEFAULT_AUDIO_EXTS))


def build_weighted_file_pool(
    specs: Sequence[dict[str, Any]] | None,
    *,
    filter_rir_names: bool = False,
) -> WeightedFilePool:
    if not specs:
        return WeightedFilePool([])

    pools: list[tuple[str, list[Path], float]] = []
    for spec in specs:
        name = str(spec["name"])
        weight = float(spec.get("weight", 1.0))
        source_type = str(spec.get("type", "filelist")).lower()
        if source_type == "filelist":
            files = _paths_from_filelist(spec)
        elif source_type == "files":
            files = _paths_from_files(spec)
        else:
            raise ValueError(f"Unsupported asset source type for {name!r}: {source_type}")
        if filter_rir_names:
            files = [path for path in files if is_probable_rir_file(path)]
        if not files:
            raise ValueError(f"Asset source {name!r} resolved to zero files")
        pools.append((name, files, weight))
    return WeightedFilePool(pools)
