from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader

from .audio_degrader import AudioDegrader
from .audio_file_dataset import AudioFileDataset
from .audio_sources import HeterogeneousCleanDataset, build_clean_source
from .prompt_sampler import DegradationPromptSampler


class PairCollator:
    """Create clean/degraded pairs and optional text restoration prompts."""

    def __init__(
        self,
        degrader: AudioDegrader,
        include_degrade_info: bool = True,
        prompt_sampler: DegradationPromptSampler | None = None,
    ) -> None:
        self.degrader = degrader
        self.include_degrade_info = include_degrade_info
        self.prompt_sampler = prompt_sampler

    def __call__(self, samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
        clean_items = []
        degraded_items = []
        metadata_items = []
        degrade_info_items = []
        prompt_items = []
        prompt_metadata_items = []

        for sample in samples:
            clean = sample["clean"]
            degraded, degrade_info = self.degrader(clean, return_info=True)

            clean_items.append(clean)
            degraded_items.append(degraded)
            metadata_items.append(sample.get("metadata", {}))
            degrade_info_items.append(degrade_info)
            if self.prompt_sampler is not None:
                prompt_sample = self.prompt_sampler.sample(degrade_info, return_metadata=True)
                prompt_items.append(prompt_sample["prompt"])
                prompt_metadata_items.append(prompt_sample)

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
) -> DataLoader:
    loader_kwargs: dict[str, Any] = {}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = prefetch_factor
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
    collate_fn = PairCollator(degrader, prompt_sampler=prompt_sampler)
    common = dict(
        sample_rate=sample_rate,
        sample_size=sample_size,
        audio_channels=audio_channels,
        random_crop=random_crop,
        normalize=normalize,
    )

    if clean_sources:
        sources = [build_clean_source(spec, **common) for spec in clean_sources]
        if samples_per_epoch is None:
            samples_per_epoch = sum(len(source) for source in sources)
        dataset = HeterogeneousCleanDataset(sources, samples_per_epoch=samples_per_epoch)
        # Mixture already randomizes content; keep shuffle for epoch reordering of draw tickets.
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

    if audio_paths is None:
        raise ValueError("create_pair_dataloader requires clean_sources or audio_paths")

    dataset = AudioFileDataset(
        audio_paths,
        sample_rate=sample_rate,
        sample_size=sample_size,
        audio_channels=audio_channels,
        random_crop=random_crop,
        normalize=normalize,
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
