import json
import random
from pathlib import Path

import soundfile as sf
import torch

from online_degrade_pairs.audio_degrader import AudioDegrader
from online_degrade_pairs.audio_sources import FileListSource, HeterogeneousCleanDataset, build_clean_source
from online_degrade_pairs.asset_sources import build_weighted_file_pool
from online_degrade_pairs.filelist_manifest import load_filelist_manifest
from online_degrade_pairs.pair_collator import create_pair_dataloader
from online_degrade_pairs.weighted_file_pool import WeightedFilePool


def _write_wav(path: Path, seconds: float = 0.5, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = torch.arange(int(sr * seconds), dtype=torch.float32) / sr
    y = (0.2 * torch.sin(2 * torch.pi * 440 * t)).numpy()
    sf.write(str(path), y, sr)


def test_filelist_manifest_roundtrip(tmp_path: Path):
    root = tmp_path / "audio"
    files = []
    for i in range(3):
        rel = f"utt_{i}.wav"
        _write_wav(root / rel)
        files.append(rel)
    manifest_path = tmp_path / "demo.json"
    manifest_path.write_text(
        json.dumps(
            {
                "name": "demo",
                "root": str(root),
                "num_files": 3,
                "duration_hours": 0.01,
                "files": files,
            }
        ),
        encoding="utf-8",
    )
    manifest = load_filelist_manifest(manifest_path)
    assert len(manifest) == 3
    assert manifest.resolve(0).exists()


def test_weighted_file_pool_respects_source_weights(tmp_path: Path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    _write_wav(a / "1.wav")
    _write_wav(b / "1.wav")
    _write_wav(b / "2.wav")
    pool = WeightedFilePool(
        [
            ("tiny", [a / "1.wav"], 9.0),
            ("big", [b / "1.wav", b / "2.wav"], 1.0),
        ]
    )
    counts = {"tiny": 0, "big": 0}
    random.seed(0)
    for _ in range(2000):
        _, name = pool.sample()
        counts[name] += 1
    assert counts["tiny"] > counts["big"] * 3


def test_heterogeneous_dataset_emits_source_metadata(tmp_path: Path):
    root = tmp_path / "clean"
    for i in range(4):
        _write_wav(root / f"{i}.wav", seconds=1.0)
    manifest = tmp_path / "clean.json"
    manifest.write_text(
        json.dumps(
            {
                "name": "clean_a",
                "root": str(root),
                "num_files": 4,
                "files": [f"{i}.wav" for i in range(4)],
            }
        ),
        encoding="utf-8",
    )
    source = FileListSource(
        name="clean_a",
        filelist=manifest,
        weight=1.0,
        sample_rate=16000,
        sample_size=8000,
    )
    dataset = HeterogeneousCleanDataset([source], samples_per_epoch=8)
    sample = dataset[0]
    assert sample["clean"].shape == (1, 8000)
    assert sample["metadata"]["source_name"] == "clean_a"
    assert "source_weight" in sample["metadata"]


def test_create_pair_dataloader_with_clean_sources(tmp_path: Path):
    root = tmp_path / "clean"
    noise_root = tmp_path / "noise"
    _write_wav(root / "a.wav", seconds=1.0)
    _write_wav(noise_root / "n.wav", seconds=1.0)
    manifest = tmp_path / "clean.json"
    noise_manifest = tmp_path / "noise.json"
    manifest.write_text(
        json.dumps({"name": "clean_a", "root": str(root), "num_files": 1, "files": ["a.wav"]}),
        encoding="utf-8",
    )
    noise_manifest.write_text(
        json.dumps({"name": "noise_a", "root": str(noise_root), "num_files": 1, "files": ["n.wav"]}),
        encoding="utf-8",
    )
    noise_pool = build_weighted_file_pool(
        [{"name": "noise_a", "type": "filelist", "filelist": str(noise_manifest), "weight": 1.0}]
    )
    degrader = AudioDegrader(
        sample_rate=16000,
        noise_pool=noise_pool,
        noise_prob=1.0,
        reverb_prob=0.0,
        clip_prob=0.0,
        lowpass_prob=0.0,
        downsample_prob=0.0,
        dynamic_eq_prob=0.0,
        normalize_output=False,
    )
    loader = create_pair_dataloader(
        clean_sources=[
            {"name": "clean_a", "type": "filelist", "filelist": str(manifest), "weight": 1.0},
        ],
        samples_per_epoch=4,
        sample_rate=16000,
        sample_size=8000,
        batch_size=2,
        degrader=degrader,
        shuffle=False,
        num_workers=0,
        drop_last=True,
        prompt_library=None,
    )
    batch = next(iter(loader))
    assert batch["clean"].shape == (2, 1, 8000)
    assert batch["degraded"].shape == (2, 1, 8000)
    assert "degrade_info" in batch
    assert batch["metadata"][0]["source_name"] == "clean_a"


def test_build_clean_source_files_type(tmp_path: Path):
    root = tmp_path / "files"
    _write_wav(root / "x.wav", seconds=0.8)
    source = build_clean_source(
        {"name": "files_a", "type": "files", "paths": [str(root)], "weight": 2.0},
        sample_rate=16000,
        sample_size=4000,
    )
    assert len(source) == 1
    sample = source[0]
    assert sample["clean"].shape[-1] == 4000
