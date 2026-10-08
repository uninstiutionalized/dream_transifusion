import json
from pathlib import Path

import pytest

from evaluation.wavlm_large_sim import (
    build_wavlm_sim_pairs,
    summarize_wavlm_sim_output,
    write_wavlm_sim_jsonl,
)


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"audio")
    return path


def test_build_pairs_joins_scps_and_resolves_relative_reference(tmp_path):
    ref_root = tmp_path / "urgent"
    clean = _touch(ref_root / "simulation_non_blind" / "clean" / "0" / "fileid_1.flac")
    enhanced = _touch(tmp_path / "wav" / "fileid_1.wav")
    extra = _touch(tmp_path / "wav" / "fileid_2.wav")
    _touch(ref_root / "simulation_non_blind" / "clean" / "0" / "fileid_2.flac")
    reference_scp = tmp_path / "spk1.scp"
    reference_scp.write_text(
        "fileid_1 simulation_non_blind/clean/0/fileid_1.flac\n"
        "fileid_2 simulation_non_blind/clean/0/fileid_2.flac\n",
        encoding="utf-8",
    )
    enhanced_scp = tmp_path / "enhanced.scp"
    enhanced_scp.write_text(
        f"fileid_2 {extra}\nfileid_1 {enhanced}\n",
        encoding="utf-8",
    )

    pairs = build_wavlm_sim_pairs(
        reference_scp=reference_scp,
        enhanced_scp=enhanced_scp,
        reference_root=ref_root,
    )

    assert [row["key"] for row in pairs] == ["fileid_2", "fileid_1"]
    assert pairs[1]["prediction_audio"] == str(enhanced.resolve())
    assert pairs[1]["reference_audio"] == str(clean.resolve())

    jsonl = write_wavlm_sim_jsonl(pairs, tmp_path / "pairs.jsonl")
    first = json.loads(jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert first["key"] == "fileid_2"
    assert first["prediction_audio"] == str(extra.resolve())
    assert first["reference_audio"].endswith("fileid_2.flac")


def test_build_pairs_from_enhanced_dir(tmp_path):
    reference = _touch(tmp_path / "clean" / "utt_a.wav")
    enhanced = _touch(tmp_path / "enh" / "utt_a.flac")
    reference_scp = tmp_path / "ref.scp"
    reference_scp.write_text(f"utt_a {reference}\n", encoding="utf-8")

    pairs = build_wavlm_sim_pairs(
        reference_scp=reference_scp,
        enhanced_dir=tmp_path / "enh",
    )

    assert pairs == [
        {
            "key": "utt_a",
            "prediction_audio": str(enhanced.resolve()),
            "reference_audio": str(reference.resolve()),
        }
    ]


def test_build_pairs_requires_matching_reference_id(tmp_path):
    enhanced = _touch(tmp_path / "enh" / "utt_a.wav")
    reference_scp = tmp_path / "ref.scp"
    reference_scp.write_text(f"other {_touch(tmp_path / 'clean.wav')}\n", encoding="utf-8")
    enhanced_scp = tmp_path / "enh.scp"
    enhanced_scp.write_text(f"utt_a {enhanced}\n", encoding="utf-8")

    with pytest.raises(KeyError, match="utt_a"):
        build_wavlm_sim_pairs(reference_scp=reference_scp, enhanced_scp=enhanced_scp)


def test_summarize_strips_docker_banner_and_writes_project_files(tmp_path):
    pairs = [
        {
            "key": "utt_a",
            "prediction_audio": "/pred/a.wav",
            "reference_audio": "/ref/a.flac",
        }
    ]
    raw = tmp_path / "docker.log"
    raw.write_text(
        "CUDA Version 12.8.1\n"
        + json.dumps(
            {
                "node_id": "scoring/wavlm_large_sim",
                "version": "v1",
                "keys": ["utt_a"],
                "result": {
                    "metric_name": "sim/wavlm-large",
                    "score": 0.91,
                    "num_samples": 1,
                    "per_sample": [{"ASV": 0.91, "score": 0.91}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = summarize_wavlm_sim_output(raw, tmp_path / "eval", pairs=pairs)

    assert summary["WavLM_SpkSim"] == pytest.approx(0.91)
    assert summary["num_utterances"] == 1
    output = tmp_path / "eval"
    assert (output / "RESULTS_wavlm_spksim.txt").read_text(encoding="utf-8") == (
        "WavLM_SpkSim: 0.9100\n"
    )
    assert (output / "WavLMSpeakerSimilarity.scp").read_text(encoding="utf-8") == (
        "utt_a 0.91\n"
    )
    csv_text = (output / "wavlm_large_sim.csv").read_text(encoding="utf-8")
    assert "/pred/a.wav" in csv_text
    payload = json.loads((output / "wavlm_large_sim.json").read_text(encoding="utf-8"))
    assert payload["metric"] == "sim/wavlm-large"
