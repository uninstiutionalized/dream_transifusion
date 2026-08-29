"""Tests for length bucketing helpers and bucketed sampling."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from online_degrade_pairs.audio_degrader import AudioDegrader
from online_degrade_pairs.audio_sources import FileListSource, HeterogeneousCleanDataset
from online_degrade_pairs.filelist_manifest import build_manifest_from_files, save_filelist_manifest
from online_degrade_pairs.length_buckets import (
    LengthBucketBatchSampler,
    assign_bucket,
    bucket_sampling_weights,
    build_filelist_bucket_indices,
    normalize_bucket_boundaries,
)
from online_degrade_pairs.pair_collator import PairCollator


def test_assign_bucket_and_normalize_boundaries():
    edges = normalize_bucket_boundaries([3, 10, 20, 30, 40], max_seconds=30)
    assert edges == [3.0, 10.0, 20.0, 30.0]
    assert assign_bucket(0.5, edges) == 0
    assert assign_bucket(3.0, edges) == 1
    assert assign_bucket(9.9, edges) == 1
    assert assign_bucket(15.0, edges) == 2
    assert assign_bucket(25.0, edges) == 3
    assert assign_bucket(100.0, edges) == 3  # capped into top bucket


def test_bucket_batch_sampler_emits_homogeneous_batches():
    sampler = LengthBucketBatchSampler(
        num_batches=20,
        batch_size=4,
        bucket_weights=[1.0, 2.0, 0.0, 3.0],
    )
    for batch in sampler:
        assert len(batch) == 4
        assert len(set(batch)) == 1
        assert batch[0] in {0, 1, 3}


def test_bucket_sampling_preserves_configured_source_weights(monkeypatch):
    # Source A has 2 items split equally between buckets; source B has 8 items
    # all in bucket 1. Their configured marginal probabilities are 75% / 25%.
    per_source_buckets = [
        [[0], [1]],
        [[], list(range(8))],
    ]
    source_weights = [0.75, 0.25]

    bucket_weights = bucket_sampling_weights(per_source_buckets, source_weights)
    assert bucket_weights == [0.375, 0.625]

    dataset = HeterogeneousCleanDataset.__new__(HeterogeneousCleanDataset)
    dataset.per_source_buckets = per_source_buckets
    dataset.weights = source_weights

    captured: dict[str, list[float] | list[int]] = {}

    def fake_choices(population, weights, k):
        captured["population"] = population
        captured["weights"] = weights
        return [population[0]]

    monkeypatch.setattr("online_degrade_pairs.audio_sources.random.choices", fake_choices)
    dataset._sample_source_index_in_bucket(1)

    # In bucket 1 the unnormalized source masses are:
    # A: 0.75 * 1/2 = 0.375, B: 0.25 * 8/8 = 0.25.
    assert captured["population"] == [0, 1]
    assert captured["weights"] == [0.375, 0.25]

    # Marginalizing over buckets recovers the configured source probabilities.
    source_a_marginal = bucket_weights[0] + bucket_weights[1] * (0.375 / 0.625)
    source_b_marginal = bucket_weights[1] * (0.25 / 0.625)
    assert source_a_marginal == 0.75
    assert source_b_marginal == 0.25


def test_heterogeneous_dataset_respects_length_buckets(tmp_path: Path):
    import soundfile as sf

    root = tmp_path / "wavs"
    root.mkdir()
    # Create short / medium / long files @ 16 kHz (will be resampled in source).
    sr = 16000
    rels = []
    durations = {}
    for name, seconds in [("short.wav", 1.0), ("mid.wav", 4.0), ("long.wav", 12.0)]:
        path = root / name
        audio = (0.1 * torch.randn(int(sr * seconds))).numpy()
        sf.write(path, audio, sr)
        rels.append(name)
        durations[name] = float(seconds)

    manifest_path = tmp_path / "manifest.json"
    save_filelist_manifest(build_manifest_from_files("toy", root, rels), manifest_path)
    dur_dir = tmp_path / "duration_index"
    dur_dir.mkdir()
    (dur_dir / "toy.durations.json").write_text(
        json.dumps({"name": "toy", "status": "ok", "durations": durations}),
        encoding="utf-8",
    )

    source = FileListSource(
        name="toy",
        filelist=manifest_path,
        weight=1.0,
        sample_rate=16000,
        sample_size=16000 * 15,
        variable_length=True,
    )
    dataset = HeterogeneousCleanDataset(
        [source],
        samples_per_epoch=32,
        length_bucketing=True,
        length_bucket_boundaries_sec=[3, 10, 15],
        duration_index_dir=dur_dir,
        max_seconds=15.0,
    )
    assert dataset.bucket_boundaries_sec == [3.0, 10.0, 15.0]
    # short -> bucket0, mid -> bucket1, long -> bucket2
    assert dataset.per_source_buckets[0][0] == [0]
    assert dataset.per_source_buckets[0][1] == [1]
    assert dataset.per_source_buckets[0][2] == [2]

    for bucket_id, expected_max in ((0, 3.0), (1, 10.0), (2, 15.0)):
        for _ in range(5):
            sample = dataset[bucket_id]
            dur = float(sample["metadata"]["duration_seconds"])
            assert sample["metadata"]["length_bucket"] == bucket_id
            assert dur < expected_max or abs(dur - expected_max) < 1e-3 or bucket_id == 2


def test_pair_collator_passes_original_sample_rate_for_sr_gate():
    degrader = AudioDegrader(
        sample_rate=24000,
        noise_prob=0.0,
        reverb_prob=0.0,
        clip_prob=0.0,
        lowpass_prob=1.0,
        downsample_prob=1.0,
        dynamic_eq_prob=0.0,
        normalize_output=False,
    )
    collator = PairCollator(degrader, variable_length=True, prompt_sampler=None)
    clean = torch.randn(1, 2400)
    batch = collator(
        [
            {
                "clean": clean,
                "metadata": {"original_sample_rate": 16000},
            }
        ]
    )
    info = batch["degrade_info"][0]
    assert info["sr_bandwidth_degrade_allowed"] is False
    assert "lowpass" not in info["applied"]
    assert "downsample" not in info["applied"]


def test_build_filelist_bucket_indices_missing_keys_partial():
    durations = {"a.wav": 1.0, "b.wav": 8.0}
    buckets = build_filelist_bucket_indices(
        ["a.wav", "b.wav", "missing.wav"],
        durations,
        [3.0, 10.0],
        source_name="toy",
    )
    assert buckets[0] == [0]
    assert buckets[1] == [1]


def test_filelist_buckets_accept_utterance_id_duration_keys():
    buckets = build_filelist_bucket_indices(
        ["train-clean-100/1/2/utt_a.wav", "train-other-500/3/4/utt_b.wav"],
        {"utt_a": 2.0, "utt_b": 8.0},
        [3.0, 10.0],
        source_name="libritts_r",
    )
    assert buckets == [[0], [1]]
