"""Globally sorted frame batches, shared through mmap and shuffled per epoch."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from torch.utils.data import Sampler

from sense.data.paper_online import sample_seed


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class DurationBatchIndex:
    def __init__(self, descriptor):
        self.descriptor = str(Path(descriptor).resolve())
        self.metadata = json.loads(Path(self.descriptor).read_text())
        if self.metadata["format"] != "sense_duration_batches_v1":
            raise ValueError(f"Unsupported batch index: {descriptor}")
        root = Path(self.descriptor).parent
        self.indices = np.load(root / self.metadata["indices"], mmap_mode="r", allow_pickle=False)
        self.offsets = np.load(root / self.metadata["offsets"], mmap_mode="r", allow_pickle=False)
        if (
            self.indices.dtype != np.dtype("int64")
            or self.offsets.dtype != np.dtype("int64")
            or self.indices.shape != (self.metadata["num_files"],)
            or self.offsets.shape != (self.metadata["num_batches"] + 1,)
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.indices)
            or np.any(np.diff(self.offsets) <= 0)
        ):
            raise ValueError(f"Invalid batch index: {descriptor}")

    def __len__(self):
        return self.metadata["num_batches"]

    def __getitem__(self, batch_id):
        start, end = self.offsets[batch_id : batch_id + 2]
        return self.indices[start:end]

    def __reduce__(self):
        return type(self), (self.descriptor,)


def prepare_duration_batches(inventory, cache_dir, *, frame_budget, max_samples, max_seconds):
    """Build once per inventory/limits, without materializing any audio paths.

    Content hashes invalidate the cache if a duration file or manifest changes.
    A lock and an atomic descriptor publish protect simultaneous job startup.
    """
    if not len(inventory) or max_samples < 1 or not 0.4 <= max_seconds <= 30:
        raise ValueError("Invalid duration batch limits")
    if frame_budget < math.ceil(max_seconds * 24000 / 256):
        raise ValueError("One maximum-length utterance must fit the per-rank frame budget")
    sources = []
    for descriptor in inventory.descriptors:
        info = json.loads(Path(descriptor).read_text())
        sources.append(
            {
                "descriptor": descriptor,
                "descriptor_sha256": _sha256(descriptor),
                "durations_sha256": _sha256(info["durations_f64le"]),
            }
        )
    recipe = {
        "format": "sense_duration_batches_v1",
        "sources": sources,
        "frame_budget": frame_budget,
        "max_samples": max_samples,
        "max_seconds": max_seconds,
        "num_files": len(inventory),
    }
    fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    root = Path(cache_dir).resolve() / fingerprint
    root.mkdir(parents=True, exist_ok=True)
    descriptor = root / "batches.json"
    with (root / ".prepare.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if descriptor.exists():
            index = DurationBatchIndex(descriptor)
            if index.metadata["fingerprint"] != fingerprint:
                raise ValueError(f"Batch cache fingerprint mismatch: {descriptor}")
            return index
        durations = np.concatenate([inventory.duration_array(part) for part in range(len(inventory.paths))])
        if not np.isfinite(durations).all() or np.any(durations < 0.4):
            raise ValueError("Invalid clean duration in batch inventory")
        np.minimum(durations, max_seconds, out=durations)
        order = np.argsort(durations, kind="stable")
        frames = np.ceil(durations[order] * 24000 / 256).astype(np.int64)
        del durations
        offsets, total, size = [0], 0, 0
        for position, count in enumerate(frames):
            count = int(count)
            if size and (total + count > frame_budget or size == max_samples):
                offsets.append(position)
                total, size = 0, 0
            total += count
            size += 1
        offsets.append(len(order))
        for name, array in (("indices.npy", order), ("offsets.npy", np.asarray(offsets, dtype=np.int64))):
            temporary = root / (name + ".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, array, allow_pickle=False)
            temporary.replace(root / name)
        metadata = {
            **recipe,
            "fingerprint": fingerprint,
            "num_batches": len(offsets) - 1,
            "indices": "indices.npy",
            "offsets": "offsets.npy",
        }
        temporary = descriptor.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, indent=2) + "\n")
        temporary.replace(descriptor)
    return DurationBatchIndex(descriptor)


class DurationBatchSampler(Sampler):
    """Shuffle sorted batches each epoch, then interleave batches across ranks.

    The global batch ordinal is microbatch * world_size + rank. Epoch boundaries
    can fall inside a distributed step: this covers every batch exactly once per
    epoch without dropping or duplicating a tail to make ranks evenly divisible.
    Resume computes the ordinal directly; no old batches or audio are replayed.
    """

    def __init__(self, index, *, seed, rank, world_size, accumulation, start_update, end_update):
        if not 0 <= rank < world_size or accumulation < 1 or not 0 <= start_update <= end_update:
            raise ValueError("Invalid distributed sampler limits")
        self.index, self.seed, self.rank, self.world_size = index, seed, rank, world_size
        self.frame_budget = index.metadata["frame_budget"]
        self.start_micro, self.end_micro = start_update * accumulation, end_update * accumulation

    def __len__(self):
        return self.end_micro - self.start_micro

    def __iter__(self):
        last_epoch, permutation = None, None
        for micro in range(self.start_micro, self.end_micro):
            ordinal = micro * self.world_size + self.rank
            epoch, position = divmod(ordinal, len(self.index))
            if epoch != last_epoch:
                rng = np.random.default_rng(sample_seed(self.seed, "duration_batches", epoch))
                permutation = rng.permutation(len(self.index))
                last_epoch = epoch
            batch_id = int(permutation[position])
            yield [
                (int(item), sample_seed(self.seed, "degradation", ordinal, int(item)), micro)
                for item in self.index[batch_id]
            ]


def select_stress_batches(index, inventory):
    """Pick real batches maximizing padded attention area, frame count and size.

    Inspect every batch, including the short residual at the end. Attention
    area is a shape-based stress proxy, not an estimate of allocator memory.
    """
    frames = np.concatenate([inventory.duration_array(part) for part in range(len(inventory.paths))])
    frames = np.ceil(np.minimum(frames, index.metadata["max_seconds"]) * 24000 / 256).astype(np.int64)
    sorted_frames = frames[index.indices]
    offsets = index.offsets
    sizes = np.diff(offsets)
    longest = sorted_frames[offsets[1:] - 1]
    sums = np.add.reduceat(sorted_frames, offsets[:-1])
    scores = {
        "attention": sizes * longest * longest,
        "frames": sizes * longest,
        "samples": sizes,
    }
    selected = []
    for name, values in scores.items():
        # Break ties towards larger padded frame counts, including max_samples.
        candidates = np.flatnonzero(values == values.max())
        batch_id = int(candidates[np.argmax((sizes * longest)[candidates])])
        selected.append(
            {
                "case": name,
                "batch_id": batch_id,
                "samples": int(sizes[batch_id]),
                "min_frames": int(sorted_frames[offsets[batch_id]]),
                "max_frames": int(longest[batch_id]),
                "valid_frames_estimate": int(sums[batch_id]),
                "padded_frames_estimate": int(sizes[batch_id] * longest[batch_id]),
                "attention_area": int(sizes[batch_id] * longest[batch_id] ** 2),
            }
        )
    return selected


class StressBatchSampler(Sampler):
    """Finite diagnostic stream: two consecutive updates per selected extreme."""

    def __init__(self, index, selected, *, seed, rank, start_update, end_update, accumulation):
        self.index, self.selected, self.seed, self.rank = index, selected, seed, rank
        self.frame_budget = index.metadata["frame_budget"]
        self.start, self.end, self.accumulation = start_update, end_update, accumulation

    def __len__(self):
        return (self.end - self.start) * self.accumulation

    def __iter__(self):
        for micro in range(self.start * self.accumulation, self.end * self.accumulation):
            case = (micro // self.accumulation // 2) % len(self.selected)
            for_batch = self.index[self.selected[case]["batch_id"]]
            yield [
                (int(item), sample_seed(self.seed, "stress", self.rank, micro, int(item)), micro) for item in for_batch
            ]
