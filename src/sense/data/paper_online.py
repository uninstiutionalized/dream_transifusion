"""Deterministic online pairs, mmap inventories, and update-addressable batches."""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from sense.data.packed_manifest import PackedPaths
from sense.data.paper_degradation import PaperDegrader, read_audio


def sample_seed(seed, *parts):
    value = ":".join(str(p) for p in (seed, *parts)).encode()
    return int.from_bytes(hashlib.blake2b(value, digest_size=8).digest(), "little")


class Inventory:
    def __init__(self, descriptors):
        self.descriptors = [str(p) for p in descriptors]
        self.paths = [PackedPaths(p) for p in descriptors]
        self.ends = np.cumsum([len(p) for p in self.paths]).tolist()
        self._durations = {}

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def locate(self, index):
        part = bisect.bisect_right(self.ends, index)
        return part, index - (self.ends[part - 1] if part else 0)

    def __getitem__(self, index):
        part, local = self.locate(index)
        return self.paths[part][local]

    def duration_array(self, part):
        if part not in self._durations:
            info = json.loads(Path(self.descriptors[part]).read_text())
            self._durations[part] = np.memmap(info["durations_f64le"], dtype="<f8", mode="r")
            if len(self._durations[part]) != len(self.paths[part]):
                raise ValueError("Duration index size mismatch")
        return self._durations[part]

    def duration(self, index):
        part, local = self.locate(index)
        return float(self.duration_array(part)[local])

    def __reduce__(self):
        return type(self), (self.descriptors,)


class FrameBatchSampler(Sampler):
    """Global frame budget is split across ranks and accumulation microbatches.

    Every batch is a pure function of (seed, microbatch, rank). Resume can start
    directly at an update without replaying millions of prefetched examples.
    Sampling is uniform over utterances, with replacement, as an online stream.
    The budget uses summed valid frames, like upstream DynamicBatchSampler.
    """

    def __init__(
        self,
        inventory,
        *,
        seed,
        rank,
        world_size,
        global_frames,
        accumulation,
        max_samples,
        max_seconds,
        start_update,
        end_update,
    ):
        divisor = world_size * accumulation
        if global_frames % divisor:
            raise ValueError("global_frames must be divisible by world_size * accumulation")
        self.frame_budget = global_frames // divisor
        if self.frame_budget < math.ceil(max_seconds * 24000 / 256):
            raise ValueError("One maximum-length utterance must fit the per-rank frame budget")
        if max_samples < 1 or not len(inventory) or not 0.4 <= max_seconds <= 30:
            raise ValueError("Invalid sampler limits")
        self.inventory, self.seed, self.rank = inventory, seed, rank
        self.max_samples, self.max_seconds = max_samples, max_seconds
        self.start_micro, self.end_micro = start_update * accumulation, end_update * accumulation

    def __len__(self):
        return self.end_micro - self.start_micro

    def __iter__(self):
        for micro in range(self.start_micro, self.end_micro):
            rng = random.Random(sample_seed(self.seed, micro, self.rank))
            batch, frames = [], 0
            for _ in range(self.max_samples):
                index = rng.randrange(len(self.inventory))
                count = math.ceil(min(self.inventory.duration(index), self.max_seconds) * 24000 / 256)
                if batch and frames + count > self.frame_budget:
                    break
                batch.append((index, rng.getrandbits(63), micro))
                frames += count
            yield batch


class PaperOnlineDataset(Dataset):
    def __init__(self, data, degradation, noise_inventory="original", max_seconds=30):
        self.clean = Inventory(data["clean"])
        self.noise = Inventory(data["noise"][noise_inventory])
        self.rir = Inventory(data["rir"])
        self.degrader = PaperDegrader(degradation, self.noise, self.rir)
        self.max_samples = int(max_seconds * 24000)

    def __len__(self):
        return len(self.clean)

    def __getitem__(self, key):
        index, seed, micro = key
        path = self.clean[index]
        rng = random.Random(seed)
        clean = read_audio(path)
        offset = rng.randrange(max(0, clean.numel() - self.max_samples) + 1)
        clean = clean[offset : offset + self.max_samples]
        if clean.numel() < 9600 or clean.square().mean() <= 0:
            raise ValueError(f"Short/silent clean audio: {path}")
        clean, degraded, info = self.degrader(clean, rng)
        if not torch.isfinite(degraded).all() or clean.shape != degraded.shape:
            raise ValueError(f"Invalid simulated pair: {path}")
        info.update(clean=str(path), clean_offset=offset, seed=seed, microbatch=micro, samples=clean.numel())
        return {"clean": clean, "degraded": degraded, "metadata": info}


def collate_pairs(items):
    # Reflect-padding/STFT and resampling must see each true length, not the
    # zero-padded length of the longest member of the batch.
    return items


def worker_init(_):
    torch.set_num_threads(1)
