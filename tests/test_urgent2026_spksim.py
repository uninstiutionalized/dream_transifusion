import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from evaluation.urgent2026_spksim import (
    RawNet3SpeakerSimilarity,
    align_enhanced_to_reference,
    calculate_urgent2026_spksim,
    load_speaker_pairs,
    speaker_similarity_metric,
)


class _EmbeddingModel:
    def __call__(self, audio):
        return torch.as_tensor(audio[:2]).reshape(1, 2)


def test_speaker_similarity_is_embedding_cosine_not_audio_average():
    model = _EmbeddingModel()

    same = speaker_similarity_metric(
        model,
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([1.0, 0.0], dtype=np.float32),
        16_000,
    )
    opposite = speaker_similarity_metric(
        model,
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([-1.0, 0.0], dtype=np.float32),
        16_000,
    )

    assert same == pytest.approx(1.0)
    assert opposite == pytest.approx(-1.0)


def test_scp_join_preserves_enhanced_order_and_last_reference_wins(tmp_path):
    first = tmp_path / "first.wav"
    replacement = tmp_path / "replacement.wav"
    second = tmp_path / "second.wav"
    enhanced_a = tmp_path / "enhanced-a.wav"
    enhanced_b = tmp_path / "enhanced-b.wav"
    for path in (first, replacement, second, enhanced_a, enhanced_b):
        path.write_bytes(b"exists")
    reference_scp = tmp_path / "reference.scp"
    reference_scp.write_text(
        f"a {first}\n"
        f"b {second}\n"
        f"a {replacement}\n",
        encoding="utf-8",
    )
    enhanced_scp = tmp_path / "enhanced.scp"
    enhanced_scp.write_text(
        f"b {enhanced_b}\n"
        f"a {enhanced_a}\n",
        encoding="utf-8",
    )

    pairs = load_speaker_pairs(reference_scp, enhanced_scp)

    assert [pair.utt_id for pair in pairs] == ["b", "a"]
    assert pairs[1].reference_path == replacement.resolve()


class _EvalState:
    def __init__(self):
        self.eval_called = False

    def eval(self):
        self.eval_called = True


class _FakeSpeech2Embedding(_EmbeddingModel):
    def __init__(self):
        self.spk_model = _EvalState()


def _write_float_wav(path: Path, samples: np.ndarray, sample_rate: int = 16_000):
    sf.write(str(path), samples, sample_rate, subtype="FLOAT")


def test_align_enhanced_to_reference_resamples_and_matches_length():
    reference = np.ones(12, dtype=np.float32)
    enhanced = np.full(5, 0.5, dtype=np.float32)

    aligned_ref, aligned_enh, sample_rate = align_enhanced_to_reference(
        reference, 16_000, enhanced, 16_000
    )

    assert sample_rate == 16_000
    assert aligned_ref.shape == (12,)
    assert aligned_enh.shape == (12,)
    np.testing.assert_allclose(aligned_enh[:5], 0.5)
    np.testing.assert_allclose(aligned_enh[5:], 0.0)

    long_enhanced = np.arange(20, dtype=np.float32)
    _, cropped, _ = align_enhanced_to_reference(
        reference, 16_000, long_enhanced, 16_000
    )
    np.testing.assert_array_equal(cropped, long_enhanced[:12])

    stereo = np.stack([np.zeros(5, dtype=np.float32), np.ones(5, dtype=np.float32)], axis=1)
    _, mono, _ = align_enhanced_to_reference(reference[:8], 16_000, stereo, 16_000)
    np.testing.assert_allclose(mono[:5], 0.5)

    ref_48k = np.ones(96, dtype=np.float32)
    enh_24k = np.full(48, 0.25, dtype=np.float32)
    _, resampled, rate = align_enhanced_to_reference(ref_48k, 48_000, enh_24k, 24_000)
    assert rate == 48_000
    assert resampled.shape == (96,)


def test_predictor_aligns_mismatched_enhanced_audio_in_memory(tmp_path):
    reference = tmp_path / "reference.wav"
    enhanced = tmp_path / "enhanced.wav"
    _write_float_wav(reference, np.ones(8, dtype=np.float32), 16_000)
    _write_float_wav(enhanced, np.ones(5, dtype=np.float32), 16_000)
    fake = _FakeSpeech2Embedding()
    predictor = RawNet3SpeakerSimilarity(device="cpu", model=fake)

    score = predictor.score_pair(reference, enhanced)

    assert score == pytest.approx(1.0)
    assert fake.spk_model.eval_called


class _FakePredictor:
    model_tag = "espnet/voxcelebs12_rawnet3"

    def score_pair(self, reference_path, enhanced_path):
        return {"enhanced-a.wav": 1.0, "enhanced-b.wav": 0.5}[Path(enhanced_path).name]


def test_calculate_spksim_writes_official_and_project_outputs(tmp_path):
    reference_a = tmp_path / "reference-a.wav"
    reference_b = tmp_path / "reference-b.wav"
    enhanced_a = tmp_path / "enhanced-a.wav"
    enhanced_b = tmp_path / "enhanced-b.wav"
    for path in (reference_a, reference_b, enhanced_a, enhanced_b):
        path.write_bytes(b"exists")
    reference_scp = tmp_path / "reference.scp"
    enhanced_scp = tmp_path / "enhanced.scp"
    reference_scp.write_text(
        f"a {reference_a}\nb {reference_b}\n", encoding="utf-8"
    )
    enhanced_scp.write_text(
        f"a {enhanced_a}\nb {enhanced_b}\n", encoding="utf-8"
    )
    output = tmp_path / "results"

    rows, summary = calculate_urgent2026_spksim(
        reference_scp,
        enhanced_scp,
        output,
        device="cpu",
        predictor=_FakePredictor(),
    )

    assert [row["SpkSim"] for row in rows] == [1.0, 0.5]
    assert summary["SpkSim"] == 0.75
    assert (output / "SpeakerSimilarity.scp").read_text(encoding="utf-8") == (
        "a 1.0\nb 0.5\n"
    )
    assert (output / "RESULTS.txt").read_text(encoding="utf-8") == (
        "SpeakerSimilarity: 0.7500\n"
    )
    payload = json.loads((output / "urgent2026_spksim.json").read_text())
    assert payload["SpkSim"] == 0.75
    assert payload["num_utterances"] == 2
