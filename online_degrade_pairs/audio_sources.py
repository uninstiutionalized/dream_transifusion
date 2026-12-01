"""Clean-speech source adapters: filelist, directory scan, HF parquet."""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset

from .audio_file_dataset import (
    DEFAULT_AUDIO_EXTS,
    convert_channels,
    load_audio,
    pad_crop,
    scan_audio_files,
)
from .filelist_manifest import load_filelist_manifest


def _prepare_waveform(
    audio: torch.Tensor,
    in_sr: int,
    sample_rate: int,
    audio_channels: int,
    normalize: bool,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if audio.numel() == 0 or int(audio.shape[-1]) == 0:
        raise RuntimeError("Loaded empty audio")
    original_num_samples = int(audio.shape[-1])
    if in_sr != sample_rate:
        audio = AF.resample(audio, in_sr, sample_rate)
        if audio.numel() == 0 or int(audio.shape[-1]) == 0:
            raise RuntimeError(f"Resampling produced empty audio ({in_sr} -> {sample_rate})")
    audio = convert_channels(audio, audio_channels)
    if audio.numel() == 0 or int(audio.shape[-1]) == 0:
        raise RuntimeError("Channel conversion produced empty audio")
    if normalize:
        peak = audio.abs().amax().clamp_min(1e-8)
        audio = audio / peak
    metadata = {
        "original_sample_rate": int(in_sr),
        "target_sample_rate": int(sample_rate),
        "resampled": bool(in_sr != sample_rate),
        "original_num_samples": original_num_samples,
        "num_samples": int(audio.shape[-1]),
        "duration_seconds": original_num_samples / max(1, int(in_sr)),
    }
    return audio, metadata


def _waveform_from_array(array: Any, sample_rate: int) -> tuple[torch.Tensor, int]:
    audio_np = np.asarray(array, dtype=np.float32)
    if audio_np.ndim == 1:
        audio = torch.from_numpy(audio_np.copy()).unsqueeze(0)
    elif audio_np.ndim == 2:
        # HF audio is usually [T] or [T, C]
        if audio_np.shape[0] <= 8 and audio_np.shape[1] > audio_np.shape[0]:
            audio = torch.from_numpy(audio_np.T.copy())
        else:
            audio = torch.from_numpy(audio_np.copy()).transpose(0, 1)
    else:
        raise RuntimeError(f"Unsupported audio array shape: {audio_np.shape}")
    return audio.to(torch.float32), int(sample_rate)


class FileListSource:
    """Map-style source backed by a JSON manifest (root + relative paths)."""

    source_type = "filelist"

    def __init__(
        self,
        name: str,
        filelist: str | Path,
        weight: float,
        sample_rate: int,
        sample_size: int,
        audio_channels: int = 1,
        random_crop: bool = True,
        normalize: bool = True,
        variable_length: bool = False,
        language: str | None = None,
    ) -> None:
        if float(weight) <= 0:
            raise ValueError(f"Source {name!r} weight must be > 0")
        self.name = name
        self.weight = float(weight)
        self.language = language
        self.sample_rate = sample_rate
        self.sample_size = sample_size
        self.audio_channels = audio_channels
        self.random_crop = random_crop
        self.normalize = normalize
        self.variable_length = bool(variable_length)
        self.manifest = load_filelist_manifest(filelist)
        self.manifest.validate_sample_paths(filelist)
        self.filelist_path = str(Path(filelist).expanduser())
        self.duration_hours = self.manifest.duration_hours

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.manifest.resolve(index % len(self.manifest))
        audio, in_sr = load_audio(path)
        audio, audio_metadata = _prepare_waveform(
            audio,
            in_sr,
            sample_rate=self.sample_rate,
            audio_channels=self.audio_channels,
            normalize=self.normalize,
        )
        clean, crop_meta = pad_crop(
            audio,
            sample_size=self.sample_size,
            sample_rate=self.sample_rate,
            random_crop=self.random_crop,
            variable_length=self.variable_length,
        )
        metadata = {
            **audio_metadata,
            **crop_meta,
            "path": str(path),
            "source_name": self.name,
            "source_type": self.source_type,
            "language": self.language,
            "filelist": self.filelist_path,
        }
        return {"clean": clean.clamp(-1, 1), "metadata": metadata}


class FilesSource:
    """Map-style source that scans directories/files (legacy fallback)."""

    source_type = "files"

    def __init__(
        self,
        name: str,
        paths: str | Path | Sequence[str | Path],
        weight: float,
        sample_rate: int,
        sample_size: int,
        audio_channels: int = 1,
        random_crop: bool = True,
        normalize: bool = True,
        variable_length: bool = False,
        language: str | None = None,
        exts: Sequence[str] = DEFAULT_AUDIO_EXTS,
        min_file_bytes: int = 1024,
    ) -> None:
        if float(weight) <= 0:
            raise ValueError(f"Source {name!r} weight must be > 0")
        self.name = name
        self.weight = float(weight)
        self.language = language
        self.sample_rate = sample_rate
        self.sample_size = sample_size
        self.audio_channels = audio_channels
        self.random_crop = random_crop
        self.normalize = normalize
        self.variable_length = bool(variable_length)
        scanned = scan_audio_files(paths, exts=exts)
        self.files = [path for path in scanned if path.stat().st_size >= min_file_bytes]
        if not self.files:
            raise ValueError(f"No usable audio files found for source {name!r} under: {paths}")
        self.paths = paths
        self.duration_hours = None

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.files[index % len(self.files)]
        audio, in_sr = load_audio(path)
        audio, audio_metadata = _prepare_waveform(
            audio,
            in_sr,
            sample_rate=self.sample_rate,
            audio_channels=self.audio_channels,
            normalize=self.normalize,
        )
        clean, crop_meta = pad_crop(
            audio,
            sample_size=self.sample_size,
            sample_rate=self.sample_rate,
            random_crop=self.random_crop,
            variable_length=self.variable_length,
        )
        metadata = {
            **audio_metadata,
            **crop_meta,
            "path": str(path),
            "source_name": self.name,
            "source_type": self.source_type,
            "language": self.language,
        }
        return {"clean": clean.clamp(-1, 1), "metadata": metadata}


class HFDatasetSource:
    """Map-style source for local parquet via Hugging Face datasets."""

    source_type = "hf_parquet"

    def __init__(
        self,
        name: str,
        paths: Sequence[str],
        weight: float,
        sample_rate: int,
        sample_size: int,
        audio_channels: int = 1,
        random_crop: bool = True,
        normalize: bool = True,
        variable_length: bool = False,
        language: str | None = None,
        audio_column: str = "audio",
        cache_dir: str | None = None,
    ) -> None:
        if float(weight) <= 0:
            raise ValueError(f"Source {name!r} weight must be > 0")
        if not paths:
            raise ValueError(f"Source {name!r} requires non-empty parquet paths")
        self.name = name
        self.weight = float(weight)
        self.language = language
        self.sample_rate = sample_rate
        self.sample_size = sample_size
        self.audio_channels = audio_channels
        self.random_crop = random_crop
        self.normalize = normalize
        self.variable_length = bool(variable_length)
        self.paths = [str(Path(p).expanduser()) for p in paths]
        self.audio_column = audio_column
        self.cache_dir = cache_dir
        self._dataset = None
        self._length: int | None = None
        self.duration_hours = None

    def _ensure_dataset(self):
        if self._dataset is not None:
            return self._dataset
        try:
            from datasets import Audio, load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "HF parquet sources require the `datasets` package. "
                "Install it in the training environment."
            ) from exc
        dataset = load_dataset(
            "parquet",
            data_files=self.paths,
            split="train",
            cache_dir=self.cache_dir,
        )
        # Decode on access; keep sampling_rate from file.
        if self.audio_column in dataset.column_names:
            dataset = dataset.cast_column(self.audio_column, Audio(sampling_rate=None))
        self._dataset = dataset
        self._length = len(dataset)
        return dataset

    def __len__(self) -> int:
        if self._length is None:
            self._ensure_dataset()
        assert self._length is not None
        return self._length

    def __getitem__(self, index: int) -> dict[str, Any]:
        dataset = self._ensure_dataset()
        row = dataset[int(index) % len(dataset)]
        audio_obj = row[self.audio_column]
        if isinstance(audio_obj, dict):
            if audio_obj.get("array") is not None:
                audio, in_sr = _waveform_from_array(audio_obj["array"], int(audio_obj["sampling_rate"]))
            elif audio_obj.get("bytes") is not None:
                data, in_sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32", always_2d=True)
                audio = torch.from_numpy(data.T.copy())
            else:
                raise RuntimeError(f"Parquet row missing audio payload for source {self.name!r}")
            path = str(audio_obj.get("path") or row.get("path") or row.get("id") or f"{self.name}:{index}")
        else:
            raise RuntimeError(f"Unexpected audio column type for source {self.name!r}: {type(audio_obj)}")

        audio, audio_metadata = _prepare_waveform(
            audio,
            in_sr,
            sample_rate=self.sample_rate,
            audio_channels=self.audio_channels,
            normalize=self.normalize,
        )
        clean, crop_meta = pad_crop(
            audio,
            sample_size=self.sample_size,
            sample_rate=self.sample_rate,
            random_crop=self.random_crop,
            variable_length=self.variable_length,
        )
        metadata = {
            **audio_metadata,
            **crop_meta,
            "path": path,
            "utterance_id": str(row.get("id") or path),
            "source_name": self.name,
            "source_type": self.source_type,
            "language": self.language,
            "parquet_paths": list(self.paths),
        }
        return {"clean": clean.clamp(-1, 1), "metadata": metadata}


def build_clean_source(spec: dict[str, Any], **common) -> FileListSource | FilesSource | HFDatasetSource:
    source_type = str(spec.get("type", "filelist")).lower()
    name = str(spec["name"])
    weight = float(spec.get("weight", 1.0))
    language = spec.get("language")
    if source_type == "filelist":
        return FileListSource(
            name=name,
            filelist=spec["filelist"],
            weight=weight,
            language=language,
            **common,
        )
    if source_type == "files":
        return FilesSource(
            name=name,
            paths=spec["paths"],
            weight=weight,
            language=language,
            **common,
        )
    if source_type in {"hf_parquet", "parquet"}:
        return HFDatasetSource(
            name=name,
            paths=spec["paths"],
            weight=weight,
            language=language,
            cache_dir=spec.get("cache_dir"),
            audio_column=str(spec.get("audio_column", "audio")),
            **common,
        )
    raise ValueError(f"Unsupported clean source type: {source_type!r}")


class HeterogeneousCleanDataset(Dataset):
    """Stochastic mixture over weighted clean sources.

    When length_bucketing is enabled, ``__getitem__(bucket_id)`` samples only from
    that duration bucket (BatchSampler should yield identical bucket ids per batch).
    """

    def __init__(
        self,
        sources: Sequence[FileListSource | FilesSource | HFDatasetSource],
        samples_per_epoch: int,
        max_load_attempts: int = 64,
        *,
        length_bucketing: bool = False,
        length_bucket_boundaries_sec: Sequence[float] | None = None,
        duration_index_dir: str | Path | None = None,
        max_seconds: float | None = None,
    ) -> None:
        if not sources:
            raise ValueError("HeterogeneousCleanDataset requires at least one source")
        if int(samples_per_epoch) <= 0:
            raise ValueError("samples_per_epoch must be positive")
        self.sources = list(sources)
        total_weight = sum(source.weight for source in self.sources)
        self.weights = [source.weight / total_weight for source in self.sources]
        self.samples_per_epoch = int(samples_per_epoch)
        self.max_load_attempts = max(1, int(max_load_attempts))
        running = 0.0
        self._cumulative: list[float] = []
        for weight in self.weights:
            running += weight
            self._cumulative.append(running)

        self.length_bucketing = bool(length_bucketing)
        self.bucket_boundaries_sec: list[float] = []
        self.per_source_buckets: list[list[list[int]]] = []
        self.bucket_weights: list[float] = []
        if self.length_bucketing:
            from .length_buckets import (
                bucket_sampling_weights,
                build_filelist_bucket_indices,
                build_hf_bucket_indices,
                load_duration_values,
                normalize_bucket_boundaries,
                resolve_duration_index_path,
            )

            if duration_index_dir is None:
                raise ValueError("length_bucketing requires duration_index_dir")
            if max_seconds is None or float(max_seconds) <= 0:
                raise ValueError("length_bucketing requires positive max_seconds")
            boundaries = length_bucket_boundaries_sec or [3.0, 10.0, 20.0, float(max_seconds)]
            self.bucket_boundaries_sec = normalize_bucket_boundaries(boundaries, float(max_seconds))
            for source in self.sources:
                dur_path = resolve_duration_index_path(duration_index_dir, source.name)
                durations = load_duration_values(dur_path)
                if isinstance(source, FileListSource):
                    buckets = build_filelist_bucket_indices(
                        source.manifest.files,
                        durations,
                        self.bucket_boundaries_sec,
                        source_name=source.name,
                    )
                elif isinstance(source, HFDatasetSource):
                    dataset = source._ensure_dataset()
                    if "id" not in dataset.column_names:
                        raise RuntimeError(
                            f"Source {source.name!r} parquet has no 'id' column for duration bucketing"
                        )
                    utterance_ids = [str(x) for x in dataset["id"]]
                    buckets = build_hf_bucket_indices(
                        utterance_ids,
                        durations,
                        self.bucket_boundaries_sec,
                        source_name=source.name,
                    )
                else:
                    raise TypeError(
                        f"Length bucketing unsupported for source type {source.source_type!r} "
                        f"({source.name})"
                    )
                self.per_source_buckets.append(buckets)
            self.bucket_weights = bucket_sampling_weights(self.per_source_buckets, self.weights)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _sample_source_index(self) -> int:
        draw = random.random()
        for index, threshold in enumerate(self._cumulative):
            if draw <= threshold:
                return index
        return len(self.sources) - 1

    def _sample_source_index_in_bucket(self, bucket_id: int) -> int:
        weights = []
        eligible = []
        for source_index, source_buckets in enumerate(self.per_source_buckets):
            count = len(source_buckets[bucket_id])
            if count <= 0:
                continue
            source_total = sum(len(indices) for indices in source_buckets)
            if source_total <= 0:
                continue
            eligible.append(source_index)
            weights.append(self.weights[source_index] * count / source_total)
        if not eligible:
            raise RuntimeError(f"Length bucket {bucket_id} is empty across all sources")
        return random.choices(eligible, weights=weights, k=1)[0]

    def _load_from_source(self, source_index: int, local_index: int) -> dict[str, Any]:
        sample = self.sources[source_index][local_index]
        sample["metadata"]["source_index"] = source_index
        sample["metadata"]["source_weight"] = self.weights[source_index]
        return sample

    def _sample_in_bucket(self, bucket_id: int) -> dict[str, Any]:
        errors: list[str] = []
        bucket_id = int(bucket_id)
        if bucket_id < 0 or bucket_id >= len(self.bucket_boundaries_sec):
            raise IndexError(f"Invalid length bucket id {bucket_id}")
        for _ in range(self.max_load_attempts):
            source_index = self._sample_source_index_in_bucket(bucket_id)
            candidates = self.per_source_buckets[source_index][bucket_id]
            local_index = random.choice(candidates)
            try:
                sample = self._load_from_source(source_index, local_index)
                sample["metadata"]["length_bucket"] = bucket_id
                sample["metadata"]["length_bucket_boundaries_sec"] = list(self.bucket_boundaries_sec)
                return sample
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{self.sources[source_index].name}[{local_index}]: {exc}")
        sample_errors = "\n".join(errors[:8])
        raise RuntimeError(
            f"Failed to load a valid clean sample from length bucket {bucket_id} "
            f"after {self.max_load_attempts} attempts. First errors:\n{sample_errors}"
        )

    def __getitem__(self, index: int | tuple[int, int]) -> dict[str, Any]:
        if isinstance(index, tuple):
            # A duration-sorted sampler has already chosen the exact file.
            # Never replace it with an unrelated random file on decode failure:
            # that would silently change both the mixture and padding budget.
            source_index, local_index = index
            if not 0 <= source_index < len(self.sources) or not 0 <= local_index < len(self.sources[source_index]):
                raise IndexError(index)
            return self._load_from_source(source_index, local_index)
        if self.length_bucketing:
            return self._sample_in_bucket(int(index))
        del index  # stochastic mixture; DistributedSampler index is only a draw ticket
        errors: list[str] = []
        for _ in range(self.max_load_attempts):
            source_index = self._sample_source_index()
            source = self.sources[source_index]
            local_index = random.randrange(len(source))
            try:
                return self._load_from_source(source_index, local_index)
            except Exception as exc:  # noqa: BLE001 - retry across corrupt files/rows
                errors.append(f"{source.name}[{local_index}]: {exc}")
        sample_errors = "\n".join(errors[:8])
        raise RuntimeError(
            f"Failed to load a valid clean sample after {self.max_load_attempts} attempts. "
            f"First errors:\n{sample_errors}"
        )

    def summary(self) -> list[dict[str, Any]]:
        rows = []
        for source_index, (source, weight) in enumerate(zip(self.sources, self.weights)):
            row: dict[str, Any] = {
                "name": source.name,
                "type": source.source_type,
                "num_items": len(source),
                "weight": weight,
                "configured_weight": source.weight,
                "duration_hours": getattr(source, "duration_hours", None),
                "language": getattr(source, "language", None),
            }
            if self.length_bucketing:
                row["bucket_counts"] = [len(b) for b in self.per_source_buckets[source_index]]
            rows.append(row)
        return rows
