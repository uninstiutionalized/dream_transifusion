"""Sample-level Bernoulli mixture of SE and auxiliary ASR datasets."""

from __future__ import annotations

import random
from typing import Any

from torch.utils.data import Dataset


class MixedTaskDataset(Dataset):
    """Mix SE and ASR draw tickets while preserving duration bucketing.

    For bucketed training, the batch sampler first draws from the marginal
    bucket distribution. Every item in that bucket then independently draws
    its task from the corresponding conditional Bernoulli distribution. This
    preserves both the configured task probability and each task's duration
    distribution while keeping a batch length-homogeneous.
    """

    def __init__(
        self,
        se_dataset: Dataset,
        asr_dataset: Dataset,
        *,
        asr_probability: float,
        samples_per_epoch: int,
        length_bucketing: bool,
    ) -> None:
        probability = float(asr_probability)
        if not 0.0 < probability < 1.0:
            raise ValueError("MixedTaskDataset asr_probability must be in (0, 1)")
        if int(samples_per_epoch) <= 0:
            raise ValueError("samples_per_epoch must be positive")
        self.se_dataset = se_dataset
        self.asr_dataset = asr_dataset
        self.asr_probability = probability
        self.samples_per_epoch = int(samples_per_epoch)
        self.length_bucketing = bool(length_bucketing)
        self.bucket_boundaries_sec: list[float] = []
        self.bucket_weights: list[float] = []
        self.asr_probability_by_bucket: list[float] = []
        if self.length_bucketing:
            self._build_bucket_distribution()

    def _build_bucket_distribution(self) -> None:
        se_boundaries = list(getattr(self.se_dataset, "bucket_boundaries_sec", []))
        asr_boundaries = list(getattr(self.asr_dataset, "bucket_boundaries_sec", []))
        if not se_boundaries or not asr_boundaries:
            raise ValueError("Both task datasets must expose bucket boundaries")
        common = min(len(se_boundaries), len(asr_boundaries))
        if se_boundaries[:common] != asr_boundaries[:common]:
            raise ValueError(
                "SE and ASR bucket boundaries must share the same lower-duration prefix"
            )
        self.bucket_boundaries_sec = (
            asr_boundaries if len(asr_boundaries) >= len(se_boundaries) else se_boundaries
        )
        num_buckets = len(self.bucket_boundaries_sec)

        def normalized_weights(dataset: Dataset) -> list[float]:
            raw = [float(value) for value in getattr(dataset, "bucket_weights", [])]
            raw.extend([0.0] * (num_buckets - len(raw)))
            raw = raw[:num_buckets]
            total = sum(raw)
            if total <= 0:
                raise ValueError("Task dataset has no positive length-bucket weights")
            return [value / total for value in raw]

        se_bucket_prob = normalized_weights(self.se_dataset)
        asr_bucket_prob = normalized_weights(self.asr_dataset)
        se_probability = 1.0 - self.asr_probability
        for se_mass, asr_mass in zip(se_bucket_prob, asr_bucket_prob):
            se_joint = se_probability * se_mass
            asr_joint = self.asr_probability * asr_mass
            bucket_mass = se_joint + asr_joint
            self.bucket_weights.append(bucket_mass)
            self.asr_probability_by_bucket.append(
                asr_joint / bucket_mass if bucket_mass > 0 else 0.0
            )

    def __len__(self) -> int:
        return self.samples_per_epoch

    @staticmethod
    def _mark_task(sample: dict[str, Any], task: str) -> dict[str, Any]:
        sample["task"] = task
        metadata = sample.setdefault("metadata", {})
        metadata["task"] = task
        return sample

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.length_bucketing:
            bucket_id = int(index)
            if bucket_id < 0 or bucket_id >= len(self.bucket_weights):
                raise IndexError(f"Invalid mixed-task bucket id: {bucket_id}")
            asr_probability = self.asr_probability_by_bucket[bucket_id]
            if random.random() < asr_probability:
                return self._mark_task(self.asr_dataset[bucket_id], "asr")
            return self._mark_task(self.se_dataset[bucket_id], "se")

        if random.random() < self.asr_probability:
            return self._mark_task(self.asr_dataset[index], "asr")
        return self._mark_task(self.se_dataset[index], "se")

    def summary(self) -> dict[str, Any]:
        return {
            "asr_probability": self.asr_probability,
            "length_bucketing": self.length_bucketing,
            "bucket_boundaries_sec": list(self.bucket_boundaries_sec),
            "bucket_weights": list(self.bucket_weights),
            "asr_probability_by_bucket": list(self.asr_probability_by_bucket),
            "se_sources": self.se_dataset.summary(),
            "asr_sources": self.asr_dataset.summary(),
        }
