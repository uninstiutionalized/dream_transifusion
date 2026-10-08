import random
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader

from .audio_degrader import AudioDegrader
from .audio_file_dataset import AudioFileDataset
from .audio_sources import HeterogeneousCleanDataset, build_clean_source
from .asr_prompt_sampler import ASRPromptSampler
from .asr_sources import HeterogeneousASRDataset, build_asr_source
from .length_buckets import LengthBucketBatchSampler
from .mixed_task_dataset import MixedTaskDataset
from .prompt_sampler import DegradationPromptSampler


def _pad_waveforms(items: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad [C, T_i] waveforms to batch-max T. Returns [B, C, T], valid_lengths [B]."""
    lengths = torch.tensor([int(item.shape[-1]) for item in items], dtype=torch.long)
    max_len = int(lengths.max().item()) if lengths.numel() else 0
    channels = int(items[0].shape[0]) if items else 1
    batch = items[0].new_zeros(len(items), channels, max_len)
    for i, item in enumerate(items):
        batch[i, :, : item.shape[-1]] = item
    return batch, lengths


class PairCollator:
    """Create clean/degraded pairs and optional text restoration prompts."""

    def __init__(
        self,
        degrader: AudioDegrader,
        include_degrade_info: bool = True,
        prompt_sampler: DegradationPromptSampler | None = None,
        variable_length: bool = False,
    ) -> None:
        self.degrader = degrader
        self.include_degrade_info = include_degrade_info
        self.prompt_sampler = prompt_sampler
        self.variable_length = bool(variable_length)

    def __call__(self, samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
        clean_items = []
        degraded_items = []
        metadata_items = []
        degrade_info_items = []
        prompt_items = []
        prompt_metadata_items = []

        for sample in samples:
            clean = sample["clean"]
            metadata = sample.get("metadata", {}) or {}
            original_sr = metadata.get("original_sample_rate")
            try:
                original_sr_int = int(original_sr) if original_sr is not None else None
            except (TypeError, ValueError):
                original_sr_int = None
            sample_key = "|".join(
                str(value)
                for value in (
                    metadata.get("source_name", ""),
                    metadata.get("path", ""),
                    metadata.get("sample_offset", 0),
                    metadata.get("valid_length", clean.shape[-1]),
                )
            )
            degraded, degrade_info = self.degrader(
                clean,
                return_info=True,
                original_sample_rate=original_sr_int,
                sample_key=sample_key,
            )

            clean_items.append(clean)
            degraded_items.append(degraded)
            metadata_items.append(metadata)
            degrade_info_items.append(degrade_info)
            if self.prompt_sampler is not None:
                if degrade_info.get("deterministic") and "plan_seed" in degrade_info:
                    random_state = random.getstate()
                    random.seed(int(degrade_info["plan_seed"]) ^ 0x5DEECE66D)
                    try:
                        prompt_sample = self.prompt_sampler.sample(degrade_info, return_metadata=True)
                    finally:
                        random.setstate(random_state)
                else:
                    prompt_sample = self.prompt_sampler.sample(degrade_info, return_metadata=True)
                prompt_items.append(prompt_sample["prompt"])
                prompt_metadata_items.append(prompt_sample)

        if self.variable_length:
            clean_batch, valid_lengths = _pad_waveforms(clean_items)
            degraded_batch, _ = _pad_waveforms(degraded_items)
            batch = {
                "clean": clean_batch,
                "degraded": degraded_batch,
                "valid_lengths": valid_lengths,
                "metadata": metadata_items,
            }
        else:
            batch = {
                "clean": torch.stack(clean_items, dim=0),
                "degraded": torch.stack(degraded_items, dim=0),
                "metadata": metadata_items,
            }

        if self.include_degrade_info:
            batch["degrade_info"] = degrade_info_items
        if self.prompt_sampler is not None:
            batch["prompt"] = prompt_items
            batch["prompt_metadata"] = prompt_metadata_items

        return batch


class MixedTaskCollator:
    """Collate independently sampled SE/ASR items into one padded batch."""

    def __init__(
        self,
        degrader: AudioDegrader,
        se_prompt_sampler: DegradationPromptSampler | None,
    ) -> None:
        self.degrader = degrader
        self.se_prompt_sampler = se_prompt_sampler

    def _apply_degradation(
        self,
        clean: torch.Tensor,
        metadata: dict[str, Any],
        *,
        bypass: bool,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if bypass:
            return clean.clone(), {
                "applied": [],
                "bypassed": True,
                "degradation_mode": "none",
            }
        original_sr = metadata.get("original_sample_rate")
        try:
            original_sr_int = int(original_sr) if original_sr is not None else None
        except (TypeError, ValueError):
            original_sr_int = None
        sample_key = "|".join(
            str(value)
            for value in (
                metadata.get("source_name", ""),
                metadata.get("path", ""),
                metadata.get("sample_offset", 0),
                metadata.get("valid_length", clean.shape[-1]),
            )
        )
        return self.degrader(
            clean,
            return_info=True,
            original_sample_rate=original_sr_int,
            sample_key=sample_key,
        )

    def _se_prompt(self, degrade_info: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if self.se_prompt_sampler is None:
            return "", {}
        if degrade_info.get("deterministic") and "plan_seed" in degrade_info:
            random_state = random.getstate()
            random.seed(int(degrade_info["plan_seed"]) ^ 0x5DEECE66D)
            try:
                prompt_sample = self.se_prompt_sampler.sample(
                    degrade_info, return_metadata=True
                )
            finally:
                random.setstate(random_state)
        else:
            prompt_sample = self.se_prompt_sampler.sample(degrade_info, return_metadata=True)
        return prompt_sample["prompt"], prompt_sample

    def __call__(self, samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
        clean_items: list[torch.Tensor] = []
        degraded_items: list[torch.Tensor] = []
        tasks: list[str] = []
        transcripts: list[str] = []
        prompts: list[str] = []
        metadata_items: list[dict[str, Any]] = []
        degrade_info_items: list[dict[str, Any]] = []
        prompt_metadata_items: list[dict[str, Any]] = []

        for sample in samples:
            task = str(sample.get("task", "se")).lower()
            if task not in {"se", "asr"}:
                raise ValueError(f"Unsupported mixed training task: {task!r}")
            clean = sample["clean"]
            metadata = sample.get("metadata", {}) or {}
            degradation_mode = str(metadata.get("degradation_mode", "shared")).lower()
            bypass = task == "asr" and degradation_mode == "none"
            degraded, degrade_info = self._apply_degradation(
                clean,
                metadata,
                bypass=bypass,
            )
            degrade_info["task"] = task
            degrade_info["degradation_mode"] = degradation_mode

            if task == "asr":
                transcript = str(sample.get("transcript") or "").strip()
                if not transcript:
                    raise ValueError("ASR sample is missing a non-empty transcript")
                prompt = str(sample.get("prompt") or "")
                prompt_metadata = sample.get("prompt_metadata", {}) or {}
            else:
                transcript = ""
                prompt, prompt_metadata = self._se_prompt(degrade_info)

            clean_items.append(clean)
            degraded_items.append(degraded)
            tasks.append(task)
            transcripts.append(transcript)
            prompts.append(prompt)
            metadata_items.append(metadata)
            degrade_info_items.append(degrade_info)
            prompt_metadata_items.append(prompt_metadata)

        clean_batch, valid_lengths = _pad_waveforms(clean_items)
        degraded_batch, _ = _pad_waveforms(degraded_items)
        return {
            "clean": clean_batch,
            "degraded": degraded_batch,
            "valid_lengths": valid_lengths,
            "task": tasks,
            "transcript": transcripts,
            "prompt": prompts,
            "metadata": metadata_items,
            "degrade_info": degrade_info_items,
            "prompt_metadata": prompt_metadata_items,
        }


def _build_prompt_sampler(
    prompt_library: str | Path | None,
    prompt_dropout: float,
    prompt_generic_prob: float,
    prompt_alt_prob: float,
    prompt_professional_prob: float,
    prompt_scene_prob: float,
) -> DegradationPromptSampler | None:
    if prompt_library is None:
        return None
    return DegradationPromptSampler(
        library_path=prompt_library,
        prompt_dropout=prompt_dropout,
        generic_prob=prompt_generic_prob,
        alt_prompt_prob=prompt_alt_prob,
        professional_prompt_prob=prompt_professional_prob,
        scene_prompt_prob=prompt_scene_prob,
    )


def _make_dataloader(
    dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    drop_last: bool,
    collate_fn,
    prefetch_factor: int,
    batch_sampler=None,
) -> DataLoader:
    loader_kwargs: dict[str, Any] = {}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = prefetch_factor
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_available():
            # Workers start after model initialization; fork can inherit NPU/OMP locks.
            loader_kwargs["multiprocessing_context"] = "spawn"
    if batch_sampler is not None:
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
            **loader_kwargs,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn,
        **loader_kwargs,
    )


def create_pair_dataloader(
    audio_paths: str | Path | Sequence[str | Path] | None = None,
    *,
    sample_rate: int,
    sample_size: int,
    batch_size: int,
    degrader: AudioDegrader,
    clean_sources: Sequence[dict[str, Any]] | None = None,
    samples_per_epoch: int | None = None,
    audio_channels: int = 1,
    random_crop: bool = True,
    normalize: bool = True,
    variable_length: bool = False,
    length_bucketing: bool = False,
    length_bucket_boundaries_sec: Sequence[float] | None = None,
    duration_index_dir: str | Path | None = None,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
    prompt_library: str | Path | None = None,
    prompt_dropout: float = 0.1,
    prompt_generic_prob: float = 0.1,
    prompt_alt_prob: float = 0.25,
    prompt_professional_prob: float = 0.2,
    prompt_scene_prob: float = 0.7,
    prefetch_factor: int = 4,
) -> DataLoader:
    prompt_sampler = _build_prompt_sampler(
        prompt_library,
        prompt_dropout,
        prompt_generic_prob,
        prompt_alt_prob,
        prompt_professional_prob,
        prompt_scene_prob,
    )
    collate_fn = PairCollator(
        degrader,
        prompt_sampler=prompt_sampler,
        variable_length=variable_length,
    )
    common = dict(
        sample_rate=sample_rate,
        sample_size=sample_size,
        audio_channels=audio_channels,
        random_crop=random_crop,
        normalize=normalize,
        variable_length=variable_length,
    )

    if clean_sources:
        sources = [build_clean_source(spec, **common) for spec in clean_sources]
        if samples_per_epoch is None:
            samples_per_epoch = sum(len(source) for source in sources)
        max_seconds = float(sample_size) / float(sample_rate) if sample_rate else None
        dataset = HeterogeneousCleanDataset(
            sources,
            samples_per_epoch=samples_per_epoch,
            length_bucketing=bool(length_bucketing),
            length_bucket_boundaries_sec=length_bucket_boundaries_sec,
            duration_index_dir=duration_index_dir,
            max_seconds=max_seconds,
        )
        batch_sampler = None
        if length_bucketing:
            if not variable_length:
                raise ValueError("length_bucketing requires variable_length=True")
            num_batches = int(samples_per_epoch) // int(batch_size)
            if drop_last:
                if num_batches <= 0:
                    raise ValueError("samples_per_epoch too small for batch_size with length_bucketing")
            else:
                num_batches = max(1, (int(samples_per_epoch) + int(batch_size) - 1) // int(batch_size))
            batch_sampler = LengthBucketBatchSampler(
                num_batches=num_batches,
                batch_size=batch_size,
                bucket_weights=dataset.bucket_weights,
            )
        return _make_dataloader(
            dataset,
            batch_size=batch_size,
            shuffle=False if batch_sampler is not None else shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            collate_fn=collate_fn,
            prefetch_factor=prefetch_factor,
            batch_sampler=batch_sampler,
        )

    if audio_paths is None:
        raise ValueError("create_pair_dataloader requires clean_sources or audio_paths")
    if length_bucketing:
        raise ValueError("length_bucketing currently requires clean_sources (heterogeneous mix)")

    dataset = AudioFileDataset(
        audio_paths,
        sample_rate=sample_rate,
        sample_size=sample_size,
        audio_channels=audio_channels,
        random_crop=random_crop,
        normalize=normalize,
        variable_length=variable_length,
    )
    return _make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn,
        prefetch_factor=prefetch_factor,
    )


def create_mixed_task_dataloader(
    *,
    clean_sources: Sequence[dict[str, Any]],
    asr_sources: Sequence[dict[str, Any]],
    samples_per_epoch: int,
    sample_rate: int,
    sample_size: int,
    batch_size: int,
    degrader: AudioDegrader,
    asr_probability: float,
    audio_channels: int = 1,
    random_crop: bool = True,
    normalize: bool = True,
    length_bucketing: bool = True,
    length_bucket_boundaries_sec: Sequence[float] | None = None,
    asr_max_seconds: float = 15.0,
    asr_min_seconds: float = 0.1,
    asr_bucket_boundaries_sec: Sequence[float] = (3.0, 6.0, 10.0, 15.0),
    asr_written_probability: float = 0.5,
    duration_index_dir: str | Path | None = None,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
    prompt_library: str | Path | None = None,
    prompt_dropout: float = 0.1,
    prompt_generic_prob: float = 0.1,
    prompt_alt_prob: float = 0.25,
    prompt_professional_prob: float = 0.2,
    prompt_scene_prob: float = 0.7,
    asr_prompt_library: str | Path | None = None,
    asr_language_prompt_probability: float = 0.5,
    prefetch_factor: int = 4,
) -> DataLoader:
    if not clean_sources or not asr_sources:
        raise ValueError("Mixed training requires both clean_sources and asr_sources")
    if not 0.0 < float(asr_probability) < 1.0:
        raise ValueError("asr_probability must be in (0, 1) for mixed training")

    se_prompt_sampler = _build_prompt_sampler(
        prompt_library,
        prompt_dropout,
        prompt_generic_prob,
        prompt_alt_prob,
        prompt_professional_prob,
        prompt_scene_prob,
    )
    asr_prompt_sampler = ASRPromptSampler(
        **({} if asr_prompt_library is None else {"library_path": asr_prompt_library}),
        language_prompt_probability=asr_language_prompt_probability,
    )
    clean_common = dict(
        sample_rate=sample_rate,
        sample_size=sample_size,
        audio_channels=audio_channels,
        random_crop=random_crop,
        normalize=normalize,
        variable_length=True,
    )
    clean_dataset = HeterogeneousCleanDataset(
        [build_clean_source(spec, **clean_common) for spec in clean_sources],
        samples_per_epoch=samples_per_epoch,
        length_bucketing=bool(length_bucketing),
        length_bucket_boundaries_sec=length_bucket_boundaries_sec,
        duration_index_dir=duration_index_dir,
        max_seconds=float(sample_size) / float(sample_rate),
    )
    asr_source_objects = [
        build_asr_source(
            spec,
            sample_rate=sample_rate,
            audio_channels=audio_channels,
            normalize=normalize,
            max_seconds=asr_max_seconds,
            min_seconds=asr_min_seconds,
            bucket_boundaries_sec=asr_bucket_boundaries_sec,
            written_probability=asr_written_probability,
            prompt_sampler=asr_prompt_sampler,
        )
        for spec in asr_sources
    ]
    asr_dataset = HeterogeneousASRDataset(
        asr_source_objects,
        samples_per_epoch=samples_per_epoch,
        length_bucketing=bool(length_bucketing),
    )
    dataset = MixedTaskDataset(
        clean_dataset,
        asr_dataset,
        asr_probability=asr_probability,
        samples_per_epoch=samples_per_epoch,
        length_bucketing=bool(length_bucketing),
    )
    batch_sampler = None
    if length_bucketing:
        num_batches = int(samples_per_epoch) // int(batch_size)
        if not drop_last:
            num_batches = max(
                1, (int(samples_per_epoch) + int(batch_size) - 1) // int(batch_size)
            )
        if num_batches <= 0:
            raise ValueError("samples_per_epoch too small for mixed task batch_size")
        batch_sampler = LengthBucketBatchSampler(
            num_batches=num_batches,
            batch_size=batch_size,
            bucket_weights=dataset.bucket_weights,
        )
    return _make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=MixedTaskCollator(degrader, se_prompt_sampler),
        prefetch_factor=prefetch_factor,
        batch_sampler=batch_sampler,
    )
