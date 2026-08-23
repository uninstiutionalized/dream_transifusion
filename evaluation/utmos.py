"""UTMOS22 strong-learner inference for files or directories.

The official UTMOS22 repository points users to a separate demo for quick
prediction.  This integration uses the pinned SpeechMOS inference port, whose
checkpoint is derived from the official sarulab-speech/UTMOS22 strong learner.
It avoids UTMOS22's old fairseq/PyTorch-1.11 training environment while keeping
the published model architecture and weights.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from evaluation._quality_utils import discover_audio_files, finite_mean, write_outputs


UTMOS_HUB_REPOSITORY = "tarepan/SpeechMOS:v1.2.0"
UTMOS_HUB_MODEL = "utmos22_strong"


def _resolve_device(torch: Any, device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class UTMOS22Predictor:
    """Callable wrapper around the pinned UTMOS22 strong learner."""

    def __init__(
        self,
        device: str = "auto",
        cache_dir: str | Path | None = None,
        *,
        model: Any | None = None,
    ) -> None:
        import torch

        self.torch = torch
        self.device = _resolve_device(torch, device)
        if cache_dir is not None:
            torch.hub.set_dir(str(Path(cache_dir).expanduser().resolve()))
        if model is None:
            try:
                model = torch.hub.load(
                    UTMOS_HUB_REPOSITORY,
                    UTMOS_HUB_MODEL,
                    trust_repo=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Unable to load UTMOS22. The first run needs network access; "
                    "later runs can use the Torch Hub cache."
                ) from exc
        self.model = model.to(self.device).eval()

    def __call__(self, audio_path: str | Path) -> float:
        audio, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
        audio = np.mean(audio, axis=1, dtype=np.float32)
        if audio.size == 0:
            raise ValueError(f"Empty audio file: {audio_path}")
        waveform = self.torch.from_numpy(audio).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            score = float(self.model(waveform, int(sample_rate)).reshape(-1)[0].cpu())
        if not math.isfinite(score):
            raise ValueError(f"UTMOS22 returned a non-finite score for {audio_path}")
        return score


def calculate_utmos_score(
    testset_dir: str | Path,
    csv_path: str | Path | None = None,
    json_path: str | Path | None = None,
    *,
    device: str = "auto",
    cache_dir: str | Path | None = None,
    predictor: UTMOS22Predictor | None = None,
) -> pd.DataFrame:
    """Score every supported audio file and optionally write CSV/JSON outputs."""

    files = discover_audio_files(testset_dir)
    predictor = predictor or UTMOS22Predictor(device=device, cache_dir=cache_dir)
    rows = [{"filename": str(path), "UTMOS": predictor(path)} for path in files]
    frame = pd.DataFrame(rows)
    summary = {"UTMOS": finite_mean(frame["UTMOS"])}
    write_outputs(
        frame, summary, csv_path=csv_path, json_path=json_path, default_stem="_utmos"
    )
    if csv_path is None and json_path is None:
        print(f"UTMOS: {summary['UTMOS']:.3f}")
    return frame


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate audio with UTMOS22")
    parser.add_argument("-t", "--testset-dir", required=True, help="Audio file or directory")
    parser.add_argument(
        "-o",
        "--csv-path",
        default=None,
        help="Per-file CSV file, or a directory such as the run's eval/ folder",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Write _utmos.csv/_utmos.json into this directory (e.g. sibling eval/)",
    )
    parser.add_argument("--json-path", default=None, help="Aggregate JSON output")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--cache-dir", default=None, help="Torch Hub cache directory")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    csv_path = args.csv_path
    if csv_path is None and args.output_dir is not None:
        csv_path = str(Path(args.output_dir).expanduser()) + "/"
    calculate_utmos_score(
        args.testset_dir,
        csv_path,
        args.json_path,
        device=args.device,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
