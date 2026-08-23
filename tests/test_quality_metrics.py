import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from evaluation._quality_utils import discover_audio_files
from evaluation.nisqa import NISQAPredictor, calculate_nisqa_score
from evaluation.utmos import UTMOS22Predictor, calculate_utmos_score


def _write_wav(path: Path, value: float = 0.1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.full(1600, value, dtype=np.float32), 16000)


class _FakeUTMOS(torch.nn.Module):
    def forward(self, waveform, sample_rate):
        assert waveform.ndim == 2
        assert sample_rate == 16000
        return torch.full((waveform.shape[0],), 4.25, device=waveform.device)


def test_utmos_scores_recursive_audio_and_merges_json(tmp_path):
    _write_wav(tmp_path / "b.wav")
    _write_wav(tmp_path / "nested" / "a.WAV")
    summary_path = tmp_path / "summary.json"
    summary_path.write_text('{"OVRL": 3.0}\n', encoding="utf-8")
    csv_path = tmp_path / "utmos.csv"
    predictor = UTMOS22Predictor(device="cpu", model=_FakeUTMOS())

    frame = calculate_utmos_score(
        tmp_path,
        csv_path,
        summary_path,
        predictor=predictor,
    )

    assert frame["filename"].tolist() == [
        str((tmp_path / "b.wav").resolve()),
        str((tmp_path / "nested" / "a.WAV").resolve()),
    ]
    assert frame["UTMOS"].tolist() == [4.25, 4.25]
    assert pd.read_csv(csv_path).shape == (2, 2)
    assert json.loads(summary_path.read_text(encoding="utf-8")) == {
        "OVRL": 3.0,
        "UTMOS": 4.25,
    }


class _FakeNISQAModel:
    def __init__(self, args):
        self.args = args

    def predict(self):
        frame = pd.read_csv(Path(self.args["data_dir"]) / self.args["csv_file"])
        for index, column in enumerate(
            ("mos_pred", "noi_pred", "dis_pred", "col_pred", "loud_pred")
        ):
            frame[column] = 4.0 - index * 0.25
        return frame


def test_nisqa_maps_official_output_columns(tmp_path):
    wav_path = tmp_path / "sample.wav"
    _write_wav(wav_path)
    predictor = NISQAPredictor(
        repository=tmp_path / "unused",
        device="cpu",
        batch_size=2,
        model_factory=_FakeNISQAModel,
    )

    frame = calculate_nisqa_score(wav_path, predictor=predictor)

    assert frame.to_dict(orient="records") == [{
        "filename": str(wav_path.resolve()),
        "NISQA_MOS": 4.0,
        "NISQA_NOISINESS": 3.75,
        "NISQA_DISCONTINUITY": 3.5,
        "NISQA_COLORATION": 3.25,
        "NISQA_LOUDNESS": 3.0,
    }]


def test_discover_audio_files_rejects_empty_directory(tmp_path):
    try:
        discover_audio_files(tmp_path)
    except ValueError as exc:
        assert "No supported audio files" in str(exc)
    else:
        raise AssertionError("empty directory should fail")


def test_resolve_score_output_paths_writes_into_eval_directory(tmp_path):
    from evaluation._quality_utils import resolve_score_output_paths, write_outputs

    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    csv_path, json_path = resolve_score_output_paths(eval_dir, None, default_stem="_nisqa")
    assert csv_path == (eval_dir / "_nisqa.csv").resolve()
    assert json_path == (eval_dir / "_nisqa.json").resolve()

    file_csv = tmp_path / "custom.csv"
    csv_path, json_path = resolve_score_output_paths(file_csv, None, default_stem="_utmos")
    assert csv_path == file_csv.resolve()
    assert json_path == file_csv.with_suffix(".json").resolve()

    write_outputs(
        pd.DataFrame({"filename": ["a.wav"], "UTMOS": [3.5]}),
        {"UTMOS": 3.5},
        csv_path=eval_dir,
        default_stem="_utmos",
    )
    assert (eval_dir / "_utmos.csv").is_file()
    assert json.loads((eval_dir / "_utmos.json").read_text(encoding="utf-8")) == {
        "UTMOS": 3.5
    }
