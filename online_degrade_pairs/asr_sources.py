"""Runtime datasets backed by dual-style ASR JSONL manifests."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset

from .asr_prompt_sampler import ASRPromptSampler
from .audio_file_dataset import convert_channels, load_audio
from .length_buckets import assign_bucket, normalize_bucket_boundaries


DEGRADATION_MODES = {"none", "shared"}


def _is_uppercase_written_text(text: str) -> bool:
    cased = [char for char in text if char.lower() != char.upper()]
    return bool(cased) and all(char == char.upper() for char in cased)


class ASRManifestSource(Dataset):
    """One random-access ASR source with online duration filtering.

    The JSONL file is scanned once at construction. Only byte offsets and
    durations for eligible rows are retained, so large transcript strings do
    not all remain resident in memory. Audio is always loaded as a complete
    utterance and is never cropped or padded here.
    """

    source_type = "asr_manifest"

    def __init__(
        self,
        *,
        name: str,
        manifest: str | Path,
        weight: float,
        sample_rate: int,
        audio_channels: int = 1,
        normalize: bool = True,
        max_seconds: float = 15.0,
        min_seconds: float = 0.1,
        bucket_boundaries_sec: Sequence[float] = (3.0, 6.0, 10.0, 15.0),
        written_probability: float = 0.5,
        degradation_mode: str = "shared",
        language: str | None = None,
        audio_root: str | Path | None = None,
        prompt_sampler: ASRPromptSampler | None = None,
        duration_tolerance_sec: float = 0.05,
    ) -> None:
        if float(weight) <= 0:
            raise ValueError(f"ASR source {name!r} weight must be positive")
        if int(sample_rate) <= 0:
            raise ValueError("sample_rate must be positive")
        if not 0.0 <= float(written_probability) <= 1.0:
            raise ValueError("written_probability must be in [0, 1]")
        if float(min_seconds) < 0 or float(max_seconds) <= float(min_seconds):
            raise ValueError("Require 0 <= min_seconds < max_seconds")
        degradation_mode = str(degradation_mode).lower()
        if degradation_mode not in DEGRADATION_MODES:
            raise ValueError(
                f"Unsupported degradation_mode {degradation_mode!r}; choose from {sorted(DEGRADATION_MODES)}"
            )

        self.name = str(name)
        self.manifest_path = Path(manifest).expanduser().resolve()
        self.weight = float(weight)
        self.sample_rate = int(sample_rate)
        self.audio_channels = int(audio_channels)
        self.normalize = bool(normalize)
        self.max_seconds = float(max_seconds)
        self.min_seconds = float(min_seconds)
        self.bucket_boundaries_sec = normalize_bucket_boundaries(
            bucket_boundaries_sec,
            self.max_seconds,
        )
        self.written_probability = float(written_probability)
        self.degradation_mode = degradation_mode
        self.language_override = None if language is None else str(language)
        self.audio_root = None if audio_root is None else Path(audio_root).expanduser().resolve()
        self.prompt_sampler = prompt_sampler
        self.duration_tolerance_sec = float(duration_tolerance_sec)
        self._manifest_handle = None

        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"ASR manifest not found: {self.manifest_path}")
        self.offsets: list[int] = []
        self.durations: list[float] = []
        self.bucket_indices: list[list[int]] = [
            [] for _ in range(len(self.bucket_boundaries_sec))
        ]
        self.scan_counts: Counter[str] = Counter()
        self._scan_manifest()
        if not self.offsets:
            raise ValueError(
                f"ASR source {self.name!r} has no rows in "
                f"[{self.min_seconds}, {self.max_seconds}] seconds: {self.manifest_path}"
            )

    def _scan_manifest(self) -> None:
        with self.manifest_path.open("rb") as handle:
            line_no = 0
            while True:
                offset = handle.tell()
                raw = handle.readline()
                if not raw:
                    break
                line_no += 1
                if not raw.strip():
                    continue
                self.scan_counts["manifest_rows"] += 1
                try:
                    row = json.loads(raw)
                except Exception as exc:
                    raise ValueError(
                        f"Invalid JSON at {self.manifest_path}:{line_no}: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(f"ASR manifest row must be an object: {self.manifest_path}:{line_no}")
                try:
                    duration = float(row["duration"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Missing/invalid duration at {self.manifest_path}:{line_no}"
                    ) from exc
                if duration < self.min_seconds:
                    self.scan_counts["filtered_too_short"] += 1
                    continue
                if duration > self.max_seconds + 1e-9:
                    self.scan_counts["filtered_too_long"] += 1
                    continue
                if not row.get("path"):
                    raise ValueError(f"Missing path at {self.manifest_path}:{line_no}")
                if not (row.get("text_plain") or row.get("text_normalized")):
                    raise ValueError(
                        f"Missing text_plain/text_normalized at {self.manifest_path}:{line_no}"
                    )
                local_index = len(self.offsets)
                self.offsets.append(offset)
                self.durations.append(duration)
                bucket_id = assign_bucket(duration, self.bucket_boundaries_sec)
                self.bucket_indices[bucket_id].append(local_index)
                self.scan_counts["eligible_rows"] += 1

    def __len__(self) -> int:
        return len(self.offsets)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_manifest_handle"] = None
        return state

    def __del__(self) -> None:
        handle = getattr(self, "_manifest_handle", None)
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass

    def _read_row(self, index: int) -> dict[str, Any]:
        index = int(index) % len(self.offsets)
        if self._manifest_handle is None or self._manifest_handle.closed:
            self._manifest_handle = self.manifest_path.open("rb")
        self._manifest_handle.seek(self.offsets[index])
        row = json.loads(self._manifest_handle.readline())
        if not isinstance(row, dict):
            raise RuntimeError(f"ASR manifest row at index {index} is no longer an object")
        return row

    def _resolve_audio_path(self, row: dict[str, Any]) -> Path:
        path = Path(str(row["path"])).expanduser()
        if path.is_absolute():
            return path
        root = self.audio_root or self.manifest_path.parent
        return root / path

    def _select_transcript(self, row: dict[str, Any]) -> tuple[str, str, str]:
        plain = str(row.get("text_plain") or row.get("text_normalized") or "").strip()
        written_value = row.get("text_written")
        written = str(written_value).strip() if written_value is not None else ""
        if written and random.random() < self.written_probability:
            written_case = "upper" if _is_uppercase_written_text(written) else "standard"
            return written, "written", written_case
        if not plain:
            raise RuntimeError(f"ASR row missing plain transcript: {row.get('utterance_id')}")
        return plain, "plain", "lower"

    def _load_complete_audio(self, path: Path) -> tuple[torch.Tensor, dict[str, Any]]:
        audio, input_sample_rate = load_audio(path)
        if audio.numel() == 0 or int(audio.shape[-1]) <= 0:
            raise RuntimeError(f"Loaded empty ASR audio: {path}")
        input_samples = int(audio.shape[-1])
        actual_seconds = input_samples / float(input_sample_rate)
        if actual_seconds > self.max_seconds + self.duration_tolerance_sec:
            raise RuntimeError(
                f"ASR audio exceeds max_seconds without cropping: {actual_seconds:.3f}s > "
                f"{self.max_seconds:.3f}s ({path})"
            )
        if input_sample_rate != self.sample_rate:
            audio = AF.resample(audio, input_sample_rate, self.sample_rate)
        audio = convert_channels(audio, self.audio_channels).to(torch.float32)
        if self.normalize:
            peak = audio.abs().amax().clamp_min(1e-8)
            audio = audio / peak
        metadata = {
            "path": str(path),
            "original_sample_rate": int(input_sample_rate),
            "target_sample_rate": self.sample_rate,
            "resampled": bool(input_sample_rate != self.sample_rate),
            "original_num_samples": input_samples,
            "num_samples": int(audio.shape[-1]),
            "valid_length": int(audio.shape[-1]),
            "duration_seconds": actual_seconds,
            "truncated": False,
            "sample_offset": 0,
        }
        return audio.clamp(-1, 1), metadata

    def __getitem__(self, index: int) -> dict[str, Any]:
        local_index = int(index) % len(self.offsets)
        row = self._read_row(local_index)
        path = self._resolve_audio_path(row)
        audio, audio_metadata = self._load_complete_audio(path)
        transcript, transcript_style, written_case = self._select_transcript(row)
        language = self.language_override or str(row.get("language") or "unknown")
        metadata = {
            **audio_metadata,
            "task": "asr",
            "source_name": self.name,
            "source_type": self.source_type,
            "source_weight": self.weight,
            "manifest": str(self.manifest_path),
            "manifest_index": local_index,
            "manifest_duration": float(row["duration"]),
            "utterance_id": str(row.get("utterance_id") or path.stem),
            "language": language,
            "split": str(row.get("split") or "train"),
            "transcript_style": transcript_style,
            "written_case": written_case,
            "degradation_mode": self.degradation_mode,
        }
        sample: dict[str, Any] = {
            "clean": audio,
            "task": "asr",
            "transcript": transcript,
            "transcript_style": transcript_style,
            "language": language,
            "metadata": metadata,
        }
        if self.prompt_sampler is not None:
            prompt_sample = self.prompt_sampler.sample(
                language=language,
                transcript_style=transcript_style,
                written_case=written_case,
                return_metadata=True,
            )
            sample["prompt"] = prompt_sample["prompt"]
            sample["prompt_metadata"] = prompt_sample
        return sample

    def sample_from_bucket(self, bucket_id: int) -> dict[str, Any]:
        bucket_id = int(bucket_id)
        if bucket_id < 0 or bucket_id >= len(self.bucket_indices):
            raise IndexError(f"Invalid ASR length bucket id: {bucket_id}")
        candidates = self.bucket_indices[bucket_id]
        if not candidates:
            raise RuntimeError(f"ASR source {self.name!r} has no samples in bucket {bucket_id}")
        sample = self[random.choice(candidates)]
        sample["metadata"]["length_bucket"] = bucket_id
        sample["metadata"]["length_bucket_boundaries_sec"] = list(self.bucket_boundaries_sec)
        return sample

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.source_type,
            "manifest": str(self.manifest_path),
            "configured_weight": self.weight,
            "degradation_mode": self.degradation_mode,
            "language": self.language_override,
            "max_seconds": self.max_seconds,
            "num_items": len(self),
            "bucket_boundaries_sec": list(self.bucket_boundaries_sec),
            "bucket_counts": [len(bucket) for bucket in self.bucket_indices],
            **dict(self.scan_counts),
        }


class HeterogeneousASRDataset(Dataset):
    """Stochastic weighted mixture over ASR manifest sources."""

    def __init__(
        self,
        sources: Sequence[ASRManifestSource],
        *,
        samples_per_epoch: int,
        length_bucketing: bool = True,
        max_load_attempts: int = 64,
    ) -> None:
        if not sources:
            raise ValueError("HeterogeneousASRDataset requires at least one source")
        if int(samples_per_epoch) <= 0:
            raise ValueError("samples_per_epoch must be positive")
        boundaries = sources[0].bucket_boundaries_sec
        if any(source.bucket_boundaries_sec != boundaries for source in sources[1:]):
            raise ValueError("All ASR sources must use the same bucket boundaries")
        self.sources = list(sources)
        total_weight = sum(source.weight for source in sources)
        self.weights = [source.weight / total_weight for source in sources]
        self.samples_per_epoch = int(samples_per_epoch)
        self.length_bucketing = bool(length_bucketing)
        self.max_load_attempts = max(1, int(max_load_attempts))
        self.bucket_boundaries_sec = list(boundaries)

        self.bucket_weights = [0.0] * len(boundaries)
        for source, weight in zip(self.sources, self.weights):
            source_total = max(1, len(source))
            for bucket_id, indices in enumerate(source.bucket_indices):
                self.bucket_weights[bucket_id] += weight * len(indices) / source_total

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _sample_source(self, bucket_id: int | None = None) -> ASRManifestSource:
        eligible: list[ASRManifestSource] = []
        weights: list[float] = []
        for source, source_weight in zip(self.sources, self.weights):
            if bucket_id is None:
                mass = source_weight
            else:
                count = len(source.bucket_indices[bucket_id])
                if count <= 0:
                    continue
                mass = source_weight * count / max(1, len(source))
            if mass > 0:
                eligible.append(source)
                weights.append(mass)
        if not eligible:
            raise RuntimeError(f"No ASR source is eligible for bucket {bucket_id}")
        return random.choices(eligible, weights=weights, k=1)[0]

    def __getitem__(self, index: int) -> dict[str, Any]:
        bucket_id = int(index) if self.length_bucketing else None
        errors: list[str] = []
        for _ in range(self.max_load_attempts):
            source = self._sample_source(bucket_id)
            try:
                if bucket_id is None:
                    sample = source[random.randrange(len(source))]
                else:
                    sample = source.sample_from_bucket(bucket_id)
                sample["metadata"]["mixture_source_weight"] = self.weights[
                    self.sources.index(source)
                ]
                return sample
            except Exception as exc:  # noqa: BLE001 - retry corrupt audio from another row/source
                errors.append(f"{source.name}: {type(exc).__name__}: {exc}")
        raise RuntimeError(
            f"Failed to load ASR sample after {self.max_load_attempts} attempts. "
            f"First errors: {'; '.join(errors[:8])}"
        )

    def summary(self) -> list[dict[str, Any]]:
        rows = []
        for source, weight in zip(self.sources, self.weights):
            row = source.summary()
            row["weight"] = weight
            rows.append(row)
        return rows


def build_asr_source(
    spec: dict[str, Any],
    *,
    sample_rate: int,
    audio_channels: int = 1,
    normalize: bool = True,
    max_seconds: float = 15.0,
    min_seconds: float = 0.1,
    bucket_boundaries_sec: Sequence[float] = (3.0, 6.0, 10.0, 15.0),
    written_probability: float = 0.5,
    prompt_sampler: ASRPromptSampler | None = None,
) -> ASRManifestSource:
    return ASRManifestSource(
        name=str(spec["name"]),
        manifest=spec["manifest"],
        weight=float(spec.get("weight", 1.0)),
        sample_rate=sample_rate,
        audio_channels=audio_channels,
        normalize=normalize,
        max_seconds=max_seconds,
        min_seconds=min_seconds,
        bucket_boundaries_sec=bucket_boundaries_sec,
        written_probability=float(spec.get("written_probability", written_probability)),
        degradation_mode=str(spec.get("degradation_mode", "shared")),
        language=spec.get("language"),
        audio_root=spec.get("audio_root"),
        prompt_sampler=prompt_sampler,
    )
