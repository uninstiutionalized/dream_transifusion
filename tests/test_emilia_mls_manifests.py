import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "emilia_mls", Path(__file__).resolve().parents[1] / "scripts/build_emilia_mls_manifests.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_strict_gate_and_invalid_metadata():
    durations, stats = module.select_records([
        ("good.mp3", 3.4001, 12),
        ("boundary.mp3", 3.4, 12),
        ("below.mp3", 3.3999, 12),
        ("missing.mp3", None, 12),
        ("nan.mp3", float("nan"), 12),
        ("infinite.mp3", float("inf"), 12),
        ("empty.mp3", 3.6, 0),
    ], 3.4)
    assert durations == {"good.mp3": 12.0}
    assert stats["rejected"] == {"quality": 2, "invalid_score": 3, "invalid_duration": 1}


@pytest.mark.parametrize("path", ["/absolute.mp3", "../escape.mp3", "a/../b.mp3", "a//b.mp3", ""])
def test_reject_unsafe_paths(path):
    with pytest.raises(ValueError):
        module.select_records([(path, 3.6, 12)], 3.4)


def test_reject_duplicates():
    with pytest.raises(ValueError, match="Duplicate"):
        module.select_records([("a.mp3", 3.6, 12), ("a.mp3", 3.7, 13)], 3.4)


def test_mls_uses_calibrated_overall_and_requires_complete_train_scores(tmp_path):
    scores = tmp_path / "dnsmos.csv"
    scores.write_text("utt_id,OVRL,OVRL_raw,P808_MOS,len_in_sec\n"
                      "a.flac,3.3,4.1,4.5,12\nb.flac,3.5,4.2,4.6,13\n")
    parent = {"files": ["a.flac", "b.flac"], "num_files": 2}
    durations, _ = module.select_records(module.mls_records(parent, scores), 3.4)
    assert durations == {"b.flac": 13.0}
    parent["files"].append("missing.flac")
    parent["num_files"] = 3
    with pytest.raises(ValueError, match="Missing DNSMOS scores"):
        list(module.mls_records(parent, scores))


def test_validation_catches_missing_files_and_duration_gaps(tmp_path):
    manifest = tmp_path / "test.json"
    manifest.write_text(json.dumps({"root": str(tmp_path), "num_files": 2,
                                    "files": ["good.mp3", "missing.mp3"]}))
    (tmp_path / "good.mp3").write_bytes(b"placeholder")
    durations = tmp_path / "test.durations.json"
    durations.write_text(json.dumps({"durations": {"good.mp3": 1, "missing.mp3": 2}}))
    source = {"name": "test", "filelist": str(manifest)}
    result = module.validate_source(source, tmp_path)
    assert result["missing_or_empty"] == 1
    assert result["examples"] == [str(tmp_path / "missing.mp3")]
    durations.write_text(json.dumps({"durations": {"good.mp3": 1}}))
    with pytest.raises(ValueError, match="Duration coverage"):
        module.validate_source(source, tmp_path)


def test_reads_only_immediate_raw_emilia_batch_metadata(tmp_path):
    for index, score in enumerate((3.4, 3.6)):
        row = {"wav": f"EN_B{index:05d}/sample.mp3", "language": "en", "dnsmos": score, "duration": 9}
        (tmp_path / f"EN_B{index:05d}.jsonl").write_text(json.dumps(row) + "\n")
    nested = tmp_path / "audio"
    nested.mkdir()
    (nested / "must_not_scan.jsonl").write_text("invalid JSON")
    durations, stats = module.select_records(module.raw_emilia_records(tmp_path, "EN"), 3.4)
    assert durations == {"EN_B00001/sample.mp3": 9.0}
    assert stats["input_files"] == 2
