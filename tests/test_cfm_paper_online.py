"""Signal-level and stream/resume checks for the paper simulator."""

import json
import math
import random
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from sense.data.duration_batching import (
    DurationBatchSampler,
    StressBatchSampler,
    prepare_duration_batches,
    select_stress_batches,
)
from sense.data.paper_degradation import PaperDegrader, align_noise, mix_at_snr, read_audio
from sense.data.paper_online import FrameBatchSampler, Inventory


def make_inventory(root, durations):
    root.mkdir(parents=True, exist_ok=True)
    paths = [f"{i}.wav".encode() for i in range(len(durations))]
    (root / "paths").write_bytes(b"".join(paths))
    offsets = np.cumsum([0] + [len(p) for p in paths])
    (root / "offsets").write_bytes(b"".join(struct.pack("<Q", o) for o in offsets))
    (root / "durations").write_bytes(np.asarray(durations, dtype="<f8").tobytes())
    desc = root / "index.json"
    desc.write_text(
        json.dumps(
            {
                "format": "packed_paths_v1",
                "root": str(root),
                "num_files": len(paths),
                "path_bytes": str(root / "paths"),
                "offsets_u64le": str(root / "offsets"),
                "durations_f64le": str(root / "durations"),
            }
        )
    )
    return Inventory([desc])


class PaperDataTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.config = {
            "reverb_prob": 0,
            "clip_prob": 0,
            "bandwidth_prob": 0,
            "noise_prob": 0,
            "clip_range": [0.05, 0.9],
            "bandwidth_rates": [2000],
            "snr_db": [-10, 10],
            "amplitude_range": [1, 1],
        }

    def tearDown(self):
        self.directory.cleanup()

    def write(self, name, wave, rate=24000):
        path = self.root / name
        sf.write(path, wave, rate, subtype="FLOAT")
        return path

    def test_measured_snr(self):
        speech, noise = torch.randn(50000) * 0.1, torch.randn(50000)
        for snr in (-10, 0, 10):
            mixed, _ = mix_at_snr(speech, noise, snr)
            measured = 10 * torch.log10(speech.square().mean() / (mixed - speech).square().mean())
            self.assertAlmostEqual(float(measured), snr, places=5)
        with self.assertRaises(ValueError):
            mix_at_snr(speech, noise * 0, 0)

    def test_crop_repeat(self):
        out, offset = align_noise(torch.arange(3), 8, random.Random(3))
        self.assertEqual(out.tolist(), [0, 1, 2, 0, 1, 2, 0, 1])
        out, offset = align_noise(torch.arange(300), 80, random.Random(3))
        self.assertTrue(torch.equal(out, torch.arange(300)[offset : offset + 80]))
        self.assertGreater(offset, 0)

    def test_identity_shared_gain_and_no_mutation(self):
        wave = torch.randn(24000) * 0.1
        original = wave.clone()
        clean, degraded, info = PaperDegrader(self.config, [], [])(wave, random.Random(7))
        self.assertTrue(torch.equal(clean, wave))
        self.assertTrue(torch.equal(degraded, wave))
        self.assertTrue(torch.equal(wave, original))
        self.assertEqual(info["order"], [])

    def test_rir_delay_matches_upstream(self):
        rir = np.zeros(500, np.float32)
        rir[100] = 1
        path = self.write("rir.wav", rir)
        wave = torch.zeros(24000)
        wave[1000] = 0.2
        _, wet, info = PaperDegrader({**self.config, "reverb_prob": 1}, [], [path])(wave, random.Random(4))
        self.assertEqual(int(wet.abs().argmax()), 1024)
        self.assertAlmostEqual(float(wet.max()), 0.5, places=5)
        self.assertEqual(info["rir_start"], 76)

    def test_bandwidth_removes_high_frequencies(self):
        time = torch.arange(24000) / 24000
        wave = 0.2 * (torch.sin(2 * math.pi * 250 * time) + torch.sin(2 * math.pi * 6000 * time))
        _, wet, _ = PaperDegrader({**self.config, "bandwidth_prob": 1}, [], [])(wave, random.Random(5))
        magnitude = torch.fft.rfft(wet).abs()
        self.assertLess(float(magnitude[6000] / magnitude[250]), 0.002)
        self.assertEqual(wet.shape, wave.shape)

    def test_serial_recipe_reproducible_and_clean_preserved(self):
        wave = torch.randn(24000) * 0.1
        original = wave.clone()
        noise = self.write("noise.wav", np.random.default_rng(1).standard_normal(7000).astype(np.float32))
        rir = self.write("rir.wav", np.array([1, 0.2, 0.1], np.float32))
        cfg = {**self.config, "reverb_prob": 1, "clip_prob": 1, "bandwidth_prob": 1, "noise_prob": 1}
        degrader = PaperDegrader(cfg, [noise], [rir])
        a, b, info = degrader(wave, random.Random(7))
        aa, bb, other = degrader(wave, random.Random(7))
        self.assertTrue(torch.equal(a, aa) and torch.equal(b, bb))
        self.assertEqual(info, other)
        self.assertEqual(info["order"], ["reverb", "clip", "bandwidth", "noise"])
        self.assertTrue(torch.equal(wave, original))
        torch.testing.assert_close(a, wave * info["common_scale"])
        self.assertLessEqual(float(b.abs().max()), 1.000001)

    def test_mono_resample(self):
        time = np.arange(32000) / 32000
        mono = np.sin(2 * np.pi * 200 * time).astype(np.float32)
        path = self.write("stereo.wav", np.stack([mono, -mono / 2], axis=1), 32000)
        out = read_audio(path)
        self.assertEqual(out.shape, (24000,))
        self.assertAlmostEqual(float(out[1000:20000].square().mean()), 0.25**2 / 2, places=4)

    def test_frame_budgets_rank_diversity_and_resume(self):
        durations = np.linspace(0.4, 30, 100)
        inventory = make_inventory(self.root, durations)
        params = {
            "seed": 666,
            "rank": 0,
            "world_size": 4,
            "global_frames": 153600,
            "accumulation": 2,
            "max_samples": 32,
            "max_seconds": 30,
            "start_update": 0,
            "end_update": 10,
        }
        full = list(FrameBatchSampler(inventory, **params))
        resumed = list(FrameBatchSampler(inventory, **{**params, "start_update": 4}))
        self.assertEqual(full[8:], resumed)
        other_rank = list(FrameBatchSampler(inventory, **{**params, "rank": 1}))
        self.assertNotEqual(full, other_rank)
        for batch in full + other_rank:
            frames = sum(math.ceil(durations[index] * 24000 / 256) for index, _, _ in batch)
            self.assertLessEqual(frames, 19200)
        self.assertEqual(inventory[99], self.root / "99.wav")

    def test_duration_groups_cover_inventory_once_and_reduce_padding(self):
        durations = np.random.default_rng(6).permutation(np.linspace(0.4, 30, 1000))
        left = make_inventory(self.root / "left", durations[:400])
        right = make_inventory(self.root / "right", durations[400:])
        inventory = Inventory(left.descriptors + right.descriptors)
        index = prepare_duration_batches(
            inventory, self.root / "batches", frame_budget=19200, max_samples=32, max_seconds=30
        )
        np.testing.assert_array_equal(np.sort(index.indices), np.arange(1000))
        self.assertTrue(np.all(np.diff(durations[index.indices]) >= 0))
        valid, padded = 0, 0
        for batch_id in range(len(index)):
            batch = index[batch_id]
            frames = np.ceil(durations[batch] * 24000 / 256)
            self.assertLessEqual(frames.sum(), 19200)
            self.assertLessEqual(len(batch), 32)
            valid += frames.sum()
            padded += frames.max() * len(batch)
        self.assertLess(1 - valid / padded, 0.03)
        original_padded = (
            sum(
                durations[start : start + 32].max() * len(durations[start : start + 32])
                for start in range(0, len(durations), 32)
            )
            * 24000
            / 256
        )
        self.assertLess(padded, original_padded * 0.6)

    def test_duration_shuffle_rank_partition_epoch_tail_and_resume(self):
        inventory = make_inventory(self.root, np.random.default_rng(7).uniform(0.4, 30, 103))
        index = prepare_duration_batches(
            inventory, self.root / "batches", frame_budget=3000, max_samples=8, max_seconds=30
        )
        params = {
            "seed": 666,
            "world_size": 4,
            "accumulation": 2,
            "start_update": 0,
            "end_update": math.ceil(2 * len(index) / 8),
        }
        streams = [list(DurationBatchSampler(index, rank=rank, **params)) for rank in range(4)]
        combined = [streams[rank][micro] for micro in range(len(streams[0])) for rank in range(4)]
        epochs = []
        for epoch in range(2):
            batches = combined[epoch * len(index) : (epoch + 1) * len(index)]
            ids = [item[0] for batch in batches for item in batch]
            self.assertEqual(sorted(ids), list(range(len(inventory))))
            epochs.append([tuple(item[0] for item in batch) for batch in batches])
        self.assertNotEqual(epochs[0], epochs[1])
        self.assertEqual(set(epochs[0]), set(epochs[1]))
        seeds = [
            {item[0]: item[1] for batch in combined[epoch * len(index) : (epoch + 1) * len(index)] for item in batch}
            for epoch in range(2)
        ]
        self.assertTrue(all(seeds[0][i] != seeds[1][i] for i in seeds[0]))
        # Cross an epoch boundary and resume partway through the second epoch.
        for rank in range(4):
            start = math.ceil(len(index) / 8)
            resumed = list(DurationBatchSampler(index, rank=rank, **{**params, "start_update": start}))
            self.assertEqual(resumed, streams[rank][start * 2 :])

    def test_duration_cache_reuse_invalidation_and_crop(self):
        inventory = make_inventory(self.root, [40.0, 0.4, 3.0, 31.0, 8.0])
        kwargs = {"frame_budget": 3000, "max_samples": 32, "max_seconds": 30}
        first = prepare_duration_batches(inventory, self.root / "batches", **kwargs)
        path = Path(first.descriptor)
        timestamp = path.stat().st_mtime_ns
        again = prepare_duration_batches(inventory, self.root / "batches", **kwargs)
        self.assertEqual(again.descriptor, first.descriptor)
        self.assertEqual(path.stat().st_mtime_ns, timestamp)
        self.assertEqual(first.indices.tolist(), [1, 2, 4, 0, 3])
        (self.root / "durations").write_bytes(np.array([40.0, 2.0, 3.0, 31.0, 8.0], dtype="<f8").tobytes())
        changed = prepare_duration_batches(Inventory(inventory.descriptors), self.root / "batches", **kwargs)
        self.assertNotEqual(changed.descriptor, first.descriptor)
        with self.assertRaises(ValueError):
            prepare_duration_batches(inventory, self.root / "batches", **{**kwargs, "frame_budget": 100})

    def test_stress_selection_covers_largest_shapes(self):
        durations = np.random.default_rng(9).uniform(0.4, 40, 1234)
        inventory = make_inventory(self.root, durations)
        index = prepare_duration_batches(
            inventory, self.root / "batches", frame_budget=76800, max_samples=128, max_seconds=30
        )
        selected = select_stress_batches(index, inventory)
        scores = {"attention": [], "frames": [], "samples": []}
        for batch_id in range(len(index)):
            lengths = np.ceil(np.minimum(durations[index[batch_id]], 30) * 24000 / 256)
            scores["attention"].append(len(lengths) * lengths.max() ** 2)
            scores["frames"].append(len(lengths) * lengths.max())
            scores["samples"].append(len(lengths))
        for row in selected:
            self.assertEqual(scores[row["case"]][row["batch_id"]], max(scores[row["case"]]))
            self.assertLessEqual(row["valid_frames_estimate"], 76800)
        sampler = StressBatchSampler(index, selected, seed=666, rank=0, start_update=0, end_update=6, accumulation=1)
        batches = list(sampler)
        self.assertEqual(len(batches), 6)
        for case in range(3):
            a, b = batches[case * 2 : case * 2 + 2]
            self.assertEqual([r[0] for r in a], index[selected[case]["batch_id"]].tolist())
            self.assertEqual([r[0] for r in a], [r[0] for r in b])
            self.assertNotEqual([r[1] for r in a], [r[1] for r in b])


if __name__ == "__main__":
    unittest.main()
