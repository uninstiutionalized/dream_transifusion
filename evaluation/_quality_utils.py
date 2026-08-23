"""Shared helpers for no-reference speech-quality metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd


AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".mp3"})


def discover_audio_files(root: str | Path) -> list[Path]:
    """Return supported audio files below *root* in deterministic order."""

    root = Path(root).expanduser().resolve()
    if root.is_file():
        if root.suffix.lower() not in AUDIO_SUFFIXES:
            raise ValueError(f"Unsupported audio file: {root}")
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Audio path does not exist: {root}")

    files = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    )
    if not files:
        suffixes = ", ".join(sorted(AUDIO_SUFFIXES))
        raise ValueError(f"No supported audio files ({suffixes}) found under {root}")
    return files


def finite_mean(values: Iterable[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        raise ValueError("Metric produced no finite scores")
    return sum(finite) / len(finite)


def write_outputs(
    frame: pd.DataFrame,
    summary: Mapping[str, float],
    *,
    csv_path: str | Path | None = None,
    json_path: str | Path | None = None,
) -> None:
    """Write per-file CSV and merge aggregate values into a JSON summary."""

    resolved_csv: Path | None = None
    if csv_path is not None:
        resolved_csv = Path(csv_path).expanduser().resolve()
        resolved_csv.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(resolved_csv, index=False)

    if json_path is None and resolved_csv is not None:
        json_path = resolved_csv.with_suffix(".json")
    if json_path is None:
        return

    resolved_json = Path(json_path).expanduser().resolve()
    resolved_json.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {}
    if resolved_json.exists():
        with resolved_json.open(encoding="utf-8") as handle:
            existing = json.load(handle)
        if not isinstance(existing, dict):
            raise ValueError(f"Expected a JSON object in {resolved_json}")
        payload.update(existing)
    payload.update({key: round(float(value), 3) for key, value in summary.items()})
    with resolved_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
