import difflib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from evaluation.urgent2026_asr import (
    EvaluationItem,
    generate_transcript_cache,
    owsm_predict,
)
from evaluation._espnet_model import load_local_espnet_model_arguments
from evaluation.urgent2026_score import (
    score_transcript_caches,
    score_transcripts,
)


def _sequence_matcher_opcodes(reference, hypothesis):
    # The production path always uses python-Levenshtein. These unambiguous test
    # cases inject a stdlib opcode producer so the training environment does not
    # need the dedicated ESPnet image's scoring dependencies.
    return difflib.SequenceMatcher(a=reference, b=hypothesis).get_opcodes()


def _basic_cleaner(text: str) -> str:
    return " ".join(text.lower().split())


def _records():
    return [
        {
            "utt_id": "utt-a",
            "audio_path": "/audio/a.wav",
            "language_id": "eng",
            "reference": "A  B",
            "hypothesis": "a c",
        },
        {
            "utt_id": "utt-b",
            "audio_path": "/audio/b.wav",
            "language_id": "eng",
            "reference": "x",
            "hypothesis": "x y",
        },
    ]


def test_corpus_cer_counts_spaces_and_aggregates_edits_before_division():
    scored, summary = score_transcripts(
        _records(),
        cleaner=_basic_cleaner,
        opcode_function=_sequence_matcher_opcodes,
    )

    # WER: one replacement and one insertion over three reference words.
    assert summary["WER"] == 2 / 3
    # CER: one replacement plus insertion of " y" (including its space) over
    # four reference characters. This differs from averaging 1/3 and 2.
    assert summary["CER"] == 3 / 4
    assert summary["CAcc"] == 1 / 4
    assert summary["counts"]["CER"] == {
        "delete": 0,
        "insert": 2,
        "replace": 1,
        "equal": 3,
    }
    assert scored[0]["normalized_reference"] == "a b"


def test_scoring_writes_official_compatible_scp_and_cacc(tmp_path):
    cache = tmp_path / "transcripts.jsonl"
    cache.write_text(
        "".join(json.dumps(record) + "\n" for record in _records()),
        encoding="utf-8",
    )
    output = tmp_path / "results"

    summary = score_transcript_caches(
        [cache],
        output,
        cleaner=_basic_cleaner,
        opcode_function=_sequence_matcher_opcodes,
    )

    uid, payload_text = (output / "CER.scp").read_text(encoding="utf-8").splitlines()[0].split(
        maxsplit=1
    )
    payload = json.loads(payload_text)
    assert uid == "utt-a"
    assert payload["ref_text"] == ["a", " ", "b"]
    assert payload["hyp_text"] == ["a", " ", "c"]
    assert json.loads((output / "urgent2026_metrics.json").read_text())["CAcc"] == 0.25
    assert "CAcc: 0.2500" in (output / "RESULTS.txt").read_text(encoding="utf-8")
    assert summary["num_utterances"] == 2


class _FakeRecognizer:
    model_tag = "espnet/owsm_v3.1_ebf"
    beam_size = 5

    def __init__(self):
        self.calls = []

    def transcribe(self, audio_path: Path, language_id: str) -> str:
        self.calls.append((audio_path, language_id))
        return "cached hypothesis"


def test_transcript_cache_skips_not_available_before_opening_audio(tmp_path):
    audio = tmp_path / "exists.wav"
    audio.write_bytes(b"test fixture")
    recognizer = _FakeRecognizer()
    items = [
        EvaluationItem(
            "missing-ref",
            tmp_path / "does-not-exist.wav",
            "<not-available>",
            "eng",
        ),
        EvaluationItem("available", audio, "reference", "fra"),
    ]

    records = generate_transcript_cache(
        items,
        tmp_path / "transcripts.jsonl",
        recognizer=recognizer,
    )

    assert [record["utt_id"] for record in records] == ["available"]
    assert recognizer.calls == [(audio, "fra")]


def test_local_model_directory_uses_rewritten_config_copy(tmp_path):
    model_root = tmp_path / "model"
    config = model_root / "exp" / "config.yaml"
    stats = model_root / "stats" / "feats.npz"
    checkpoint = model_root / "exp" / "model.pth"
    config.parent.mkdir(parents=True)
    stats.parent.mkdir(parents=True)
    stats.write_bytes(b"stats")
    checkpoint.write_bytes(b"weights")
    config.write_text(
        "frontend_conf:\n"
        "  stats_file: stats/feats.npz\n"
        "token_list:\n"
        "  - <blank>\n"
        "  - .\n"
        "rir_scp: ''\n",
        encoding="utf-8",
    )
    (model_root / "meta.yaml").write_text(
        "yaml_files:\n"
        "  s2t_train_config: exp/config.yaml\n"
        "files:\n"
        "  s2t_model_file: exp/model.pth\n",
        encoding="utf-8",
    )

    arguments = load_local_espnet_model_arguments(model_root)

    prepared = Path(arguments["s2t_train_config"])
    assert prepared != config
    prepared_config = yaml.safe_load(prepared.read_text(encoding="utf-8"))
    assert prepared_config["frontend_conf"]["stats_file"] == str(stats.resolve())
    assert prepared_config["token_list"] == ["<blank>", "."]
    assert prepared_config["rir_scp"] == ""
    assert arguments["s2t_model_file"] == str(checkpoint.resolve())
    assert "stats/feats.npz" in config.read_text(encoding="utf-8")


class _BeamSearch:
    beam_size = 0


class _FakeOWSM:
    def __init__(self):
        self.beam_search = _BeamSearch()
        self.maxlenratio = None
        self.call = None

    def __call__(self, speech, previous_text, **kwargs):
        self.call = (speech, previous_text, kwargs)
        return [(None, None, None, "decoded", None)]


def test_short_form_owsm_pads_to_30_seconds_and_sets_maxlenratio():
    model = _FakeOWSM()
    speech = np.zeros(16_000, dtype=np.float32)

    result = owsm_predict(
        model,
        speech,
        16_000,
        source_language="eng",
        beam_size=5,
    )

    assert result == "decoded"
    assert len(model.call[0]) == 16_000 * 30
    assert model.maxlenratio == -10
    assert model.beam_search.beam_size == 5
    assert model.call[2] == {"lang_sym": "<eng>", "task_sym": "<asr>"}


class _FakeLongOWSM(_FakeOWSM):
    def decode_long(self, speech, **kwargs):
        self.long_kwargs = kwargs
        return [(0.0, 1.2345, "hello"), (61.0, 62.0, "world")]


def test_long_form_owsm_preserves_official_timestamp_rendering():
    model = _FakeLongOWSM()

    result = owsm_predict(
        model,
        np.zeros(16_000 * 31, dtype=np.float32),
        16_000,
        source_language="zho",
        long_form=True,
    )

    assert result == "[00:00.000 --> 00:01.234] hello\n[01:01.000 --> 01:02.000] world"
    assert model.maxlenratio == -300
    assert model.long_kwargs == {
        "condition_on_prev_text": False,
        "init_text": "",
        "end_time_threshold": "<29.00>",
        "lang_sym": "<zho>",
        "task_sym": "<asr>",
    }


class _FailingLongOWSM(_FakeOWSM):
    def decode_long(self, speech, **kwargs):
        raise RuntimeError("synthetic decode failure")


def test_long_form_failure_falls_back_to_first_30_seconds():
    model = _FailingLongOWSM()

    with pytest.warns(RuntimeWarning, match="falling back"):
        result = owsm_predict(
            model,
            np.zeros(16_000 * 31, dtype=np.float32),
            16_000,
            source_language="eng",
            long_form=True,
        )

    assert result == "decoded"
    assert len(model.call[0]) == 16_000 * 30
    assert model.maxlenratio == -300
