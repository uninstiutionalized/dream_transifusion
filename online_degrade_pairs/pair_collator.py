from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader

from .audio_degrader import AudioDegrader
from .audio_file_dataset import AudioFileDataset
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


def create_pair_dataloader(
    audio_paths: str | Path | Sequence[str | Path],
    sample_rate: int,
    sample_size: int,
    batch_size: int,
    degrader: AudioDegrader,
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
    dataset = AudioFileDataset(
        audio_paths,
        sample_rate=sample_rate,
        sample_size=sample_size,
        audio_channels=audio_channels,
        random_crop=random_crop,
        normalize=normalize,
    )
    prompt_sampler = (
        DegradationPromptSampler(
            library_path=prompt_library,
            prompt_dropout=prompt_dropout,
            generic_prob=prompt_generic_prob,
            alt_prompt_prob=prompt_alt_prob,
            professional_prompt_prob=prompt_professional_prob,
            scene_prompt_prob=prompt_scene_prob,
        )
        if prompt_library is not None
        else None
    )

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
        collate_fn=PairCollator(degrader, prompt_sampler=prompt_sampler),
        **loader_kwargs,
    )
