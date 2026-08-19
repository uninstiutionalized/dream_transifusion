import json
import pickle
import random
from pathlib import Path

import soundfile as sf
import torch

from online_degrade_pairs.asr_prompt_sampler import ASRPromptSampler
from online_degrade_pairs.asr_sources import (
    ASRManifestSource,
    HeterogeneousASRDataset,
    build_asr_source,
)


def _write_audio(path: Path, seconds: float, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    time = torch.arange(int(seconds * sample_rate), dtype=torch.float32) / sample_rate
    audio = (0.1 * torch.sin(2 * torch.pi * 220 * time)).numpy()
    sf.write(str(path), audio, sample_rate)


def _row(path: Path, duration: float, *, text_plain: str, text_written=None, language="en"):
    styles = ["plain"] + (["written"] if text_written else [])
    return {
        "path": str(path),
        "duration": duration,
        "text_plain": text_plain,
        "text_written": text_written,
        "available_styles": styles,
        "language": language,
        "source": "fixture",
        "split": "train",
        "utterance_id": path.stem,
    }


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_asr_source_filters_manifest_builds_buckets_and_never_crops(tmp_path: Path):
    durations = [2.0, 5.0, 9.0, 12.0, 20.0]
    rows = []
    for index, duration in enumerate(durations):
        audio_path = tmp_path / "audio" / f"utt_{index}.wav"
        _write_audio(audio_path, duration)
        rows.append(
            _row(
                audio_path,
                duration,
                text_plain=f"plain transcript {index}",
                text_written=f"Written transcript {index}.",
            )
        )
    manifest = tmp_path / "all_le30s.jsonl"
    _write_manifest(manifest, rows)

    source = ASRManifestSource(
        name="demo",
        manifest=manifest,
        weight=1.0,
        sample_rate=16000,
        max_seconds=15.0,
        bucket_boundaries_sec=[3, 6, 10, 15],
        written_probability=1.0,
        degradation_mode="shared",
        prompt_sampler=ASRPromptSampler(language_prompt_probability=1.0),
    )

    assert len(source) == 4
    assert source.summary()["filtered_too_long"] == 1
    assert source.summary()["bucket_counts"] == [1, 1, 1, 1]
    sample = source.sample_from_bucket(3)
    assert sample["clean"].shape == (1, 12 * 16000)
    assert sample["metadata"]["valid_length"] == 12 * 16000
    assert sample["metadata"]["truncated"] is False
    assert sample["metadata"]["sample_offset"] == 0
    assert sample["metadata"]["degradation_mode"] == "shared"
    assert sample["transcript"] == "Written transcript 3."
    assert sample["transcript_style"] == "written"
    assert "English" in sample["prompt"]
    assert "capitalization and punctuation" in sample["prompt"] or "naturally written" in sample["prompt"]


def test_gigaspeech_policy_is_metadata_driven(tmp_path: Path):
    audio_path = tmp_path / "giga.wav"
    _write_audio(audio_path, 1.0)
    manifest = tmp_path / "giga.jsonl"
    _write_manifest(
        manifest,
        [_row(audio_path, 1.0, text_plain="hello world")],
    )
    source = build_asr_source(
        {
            "name": "gigaspeech_xs",
            "manifest": str(manifest),
            "weight": 0.2,
            "degradation_mode": "none",
        },
        sample_rate=16000,
        written_probability=1.0,
        prompt_sampler=ASRPromptSampler(language_prompt_probability=0.0),
    )

    sample = source[0]
    assert sample["metadata"]["degradation_mode"] == "none"
    assert sample["metadata"]["written_case"] == "lower"
    assert sample["transcript"] == "hello world"
    assert "lowercase" in sample["prompt"]


def test_plain_alias_and_relative_audio_root(tmp_path: Path):
    audio_root = tmp_path / "corpus"
    audio_path = audio_root / "audio" / "relative.wav"
    _write_audio(audio_path, 0.5)
    manifest = tmp_path / "relative.jsonl"
    _write_manifest(
        manifest,
        [
            {
                "path": "audio/relative.wav",
                "duration": 0.5,
                "text_normalized": "normalized alias",
                "text_written": None,
                "language": "de",
                "utterance_id": "relative",
            }
        ],
    )
    source = ASRManifestSource(
        name="relative",
        manifest=manifest,
        audio_root=audio_root,
        weight=1.0,
        sample_rate=24000,
        written_probability=1.0,
    )

    sample = source[0]
    assert sample["transcript"] == "normalized alias"
    assert sample["transcript_style"] == "plain"
    assert sample["clean"].shape[-1] == 12000
    assert sample["metadata"]["resampled"] is True


def test_actual_audio_longer_than_manifest_is_rejected_without_crop(tmp_path: Path):
    audio_path = tmp_path / "mismatch.wav"
    _write_audio(audio_path, 16.0)
    manifest = tmp_path / "mismatch.jsonl"
    _write_manifest(
        manifest,
        [_row(audio_path, 14.0, text_plain="duration mismatch")],
    )
    source = ASRManifestSource(
        name="mismatch",
        manifest=manifest,
        weight=1.0,
        sample_rate=16000,
        max_seconds=15.0,
    )

    try:
        source[0]
    except RuntimeError as exc:
        assert "without cropping" in str(exc)
    else:
        raise AssertionError("Expected overlong ASR audio to be rejected")


def test_heterogeneous_asr_source_weights_and_pickle_safety(tmp_path: Path):
    sources = []
    for name, weight in (("major", 9.0), ("minor", 1.0)):
        audio_path = tmp_path / f"{name}.wav"
        _write_audio(audio_path, 1.0)
        manifest = tmp_path / f"{name}.jsonl"
        _write_manifest(manifest, [_row(audio_path, 1.0, text_plain=name)])
        sources.append(
            ASRManifestSource(
                name=name,
                manifest=manifest,
                weight=weight,
                sample_rate=16000,
            )
        )
    mixture = HeterogeneousASRDataset(sources, samples_per_epoch=100, length_bucketing=True)
    counts = {"major": 0, "minor": 0}
    random.seed(0)
    for _ in range(1000):
        counts[mixture._sample_source(bucket_id=0).name] += 1
    assert counts["major"] > counts["minor"] * 5

    # Opening a row creates a lazy file handle; pickling must drop it so each
    # persistent DataLoader worker can open its own handle safely.
    sources[0]._read_row(0)
    restored = pickle.loads(pickle.dumps(sources[0]))
    assert restored._manifest_handle is None
    assert restored[0]["transcript"] == "major"
