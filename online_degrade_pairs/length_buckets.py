"""Length-bucketing helpers for variable-length training."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from torch.utils.data import Sampler


def normalize_bucket_boundaries(boundaries_sec: Sequence[float], max_seconds: float) -> list[float]:
    """Return sorted unique positive boundaries; ensure max_seconds is the last edge."""
    edges = sorted({float(x) for x in boundaries_sec if float(x) > 0.0})
    if not edges:
        raise ValueError("length_bucket_boundaries_sec must contain at least one positive value")
    max_sec = float(max_seconds)
    if max_sec <= 0:
        raise ValueError("max_seconds must be positive for length bucketing")
    # Drop edges above max; always end at max_seconds.
    edges = [e for e in edges if e < max_sec - 1e-9]
    edges.append(max_sec)
    return edges


def assign_bucket(duration_sec: float, boundaries_sec: Sequence[float]) -> int:
    """Map duration to bucket index for edges e0<e1<...<eN (buckets [0,e0), [e0,e1), ..., [eN-1, eN])."""
    edges = list(boundaries_sec)
    if not edges:
        raise ValueError("boundaries_sec must be non-empty")
    value = max(0.0, float(duration_sec))
    # Cap into the top bucket using the final edge.
    value = min(value, float(edges[-1]))
    for index, edge in enumerate(edges):
        if value < edge - 1e-12:
            return index
    return len(edges) - 1


def load_duration_index(path: str | Path) -> dict[str, float]:
    path = Path(path).expanduser()
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Duration index must be a JSON object: {path}")
    raw = payload.get("durations")
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Duration index missing non-empty 'durations' map: {path}")
    out: dict[str, float] = {}
    for key, value in raw.items():
        out[str(key)] = float(value)
    return out


def load_duration_values(path: str | Path) -> dict[str, float] | np.ndarray:
    """Load either a keyed JSON duration index or a packed float32 table.

    The canonical Emilia manifests are packed path tables.  Their duration
    sidecars are ordered ``.f32le`` arrays with one value per manifest row;
    keeping that representation avoids materializing multi-million-entry JSON
    maps just to construct length buckets.
    """
    path = Path(path).expanduser()
    if path.suffix == ".f32le":
        values = np.fromfile(path, dtype="<f4")
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"Packed duration index is empty: {path}")
        return values
    return load_duration_index(path)


def resolve_duration_index_path(duration_index_dir: str | Path, source_name: str) -> Path:
    root = Path(duration_index_dir).expanduser()
    path = root / f"{source_name}.durations.json"
    if path.is_file():
        return path
    packed_path = root / f"{source_name}.f32le"
    if packed_path.is_file():
        return packed_path
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing duration index for source {source_name!r}: {path}. "
            f"Run scripts/scan_utterance_durations.py first."
        )
    return path


def build_filelist_bucket_indices(
    relative_files: Sequence[str],
    durations: dict[str, float] | Sequence[float] | np.ndarray,
    boundaries_sec: Sequence[float],
    *,
    source_name: str,
) -> list[list[int]]:
    num_buckets = len(boundaries_sec)
    buckets: list[list[int]] = [[] for _ in range(num_buckets)]
    missing = 0
    for index, rel in enumerate(relative_files):
        key = str(rel).replace("\\", "/")
        if isinstance(durations, dict):
            duration = durations.get(key)
            if duration is None:
                # Some migrated filelists store corpus-relative paths while
                # their older HF/parquet duration index is keyed by utterance
                # id.
                duration = durations.get(Path(key).stem)
        else:
            duration = float(durations[index]) if index < len(durations) else None
        if duration is None:
            missing += 1
            continue
        bucket = assign_bucket(duration, boundaries_sec)
        buckets[bucket].append(index)
    if missing == len(relative_files):
        raise RuntimeError(f"Source {source_name!r}: no duration keys matched the filelist")
    if sum(len(b) for b in buckets) == 0:
        raise RuntimeError(f"Source {source_name!r}: duration index produced empty buckets")
    return buckets


def build_hf_bucket_indices(
    utterance_ids: Sequence[str],
    durations: dict[str, float],
    boundaries_sec: Sequence[float],
    *,
    source_name: str,
) -> list[list[int]]:
    num_buckets = len(boundaries_sec)
    buckets: list[list[int]] = [[] for _ in range(num_buckets)]
    missing = 0
    for index, utt_id in enumerate(utterance_ids):
        key = str(utt_id)
        if key not in durations:
            missing += 1
            continue
        bucket = assign_bucket(durations[key], boundaries_sec)
        buckets[bucket].append(index)
    if missing == len(utterance_ids):
        raise RuntimeError(f"Source {source_name!r}: no duration keys matched parquet utterance ids")
    if sum(len(b) for b in buckets) == 0:
        raise RuntimeError(f"Source {source_name!r}: duration index produced empty buckets")
    return buckets


def bucket_sampling_weights(
    per_source_buckets: Sequence[Sequence[Sequence[int]]],
    source_weights: Sequence[float],
) -> list[float]:
    """Return bucket masses while preserving the configured source mixture.

    For source ``i``, ``count_i[bucket] / total_count_i`` is the conditional
    probability of that bucket given the source.  Therefore

        P(bucket) = sum_i P(source_i) * P(bucket | source_i)

    Normalizing counts per source is essential: using raw counts here would
    implicitly upweight sources that contain more utterances.
    """
    if not per_source_buckets:
        raise ValueError("per_source_buckets must be non-empty")
    num_buckets = len(per_source_buckets[0])
    weights = [0.0] * num_buckets
    for source_buckets, weight in zip(per_source_buckets, source_weights):
        if len(source_buckets) != num_buckets:
            raise ValueError("All sources must have the same number of buckets")
        source_total = sum(len(indices) for indices in source_buckets)
        if source_total <= 0:
            continue
        for bucket_id, indices in enumerate(source_buckets):
            weights[bucket_id] += float(weight) * float(len(indices)) / float(source_total)
    if sum(weights) <= 0:
        raise RuntimeError("All length buckets are empty")
    return weights


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Yield batches that share one length-bucket id (passed as dataset indices)."""

    def __init__(
        self,
        *,
        num_batches: int,
        batch_size: int,
        bucket_weights: Sequence[float],
        generator: random.Random | None = None,
    ) -> None:
        if num_batches <= 0:
            raise ValueError("num_batches must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.num_batches = int(num_batches)
        self.batch_size = int(batch_size)
        self.bucket_ids = [i for i, w in enumerate(bucket_weights) if float(w) > 0]
        self.bucket_weights = [float(bucket_weights[i]) for i in self.bucket_ids]
        if not self.bucket_ids:
            raise ValueError("bucket_weights must contain at least one positive weight")
        self._rng = generator or random.Random()

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            bucket = self._rng.choices(self.bucket_ids, weights=self.bucket_weights, k=1)[0]
            yield [bucket] * self.batch_size


def effective_duration_seconds(duration_sec: float, max_seconds: float) -> float:
    return min(max(0.0, float(duration_sec)), float(max_seconds))


def format_bucket_label(bucket_id: int, boundaries_sec: Sequence[float]) -> str:
    edges = list(boundaries_sec)
    lo = 0.0 if bucket_id == 0 else float(edges[bucket_id - 1])
    hi = float(edges[bucket_id])
    return f"[{lo:g},{hi:g})"
