"""Wrapper for the official gabrielmittag/NISQA v2.0 implementation."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import io
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd

from evaluation._quality_utils import discover_audio_files, finite_mean, write_outputs
from enhance_dream.device import resolve_device


_HERE = Path(__file__).resolve().parent
DEFAULT_NISQA_REPOSITORY = _HERE / "NISQA"
DEFAULT_NISQA_WEIGHTS = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/audio_metrics/NISQA/nisqa.tar")
NISQA_COLUMNS = {
    "mos_pred": "NISQA_MOS",
    "noi_pred": "NISQA_NOISINESS",
    "dis_pred": "NISQA_DISCONTINUITY",
    "col_pred": "NISQA_COLORATION",
    "loud_pred": "NISQA_LOUDNESS",
}


def _configure_dependency_caches() -> None:
    """Give librosa/numba and matplotlib a writable cache in read-only envs."""

    cache_root = Path(tempfile.gettempdir()) / "dream-gsr-metric-cache"
    numba_cache = cache_root / "numba"
    matplotlib_cache = cache_root / "matplotlib"
    numba_cache.mkdir(parents=True, exist_ok=True)
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(numba_cache))
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))


def _official_model_factory(repository: Path) -> Callable[[dict[str, Any]], Any]:
    model_file = repository / "nisqa" / "NISQA_model.py"
    if not model_file.is_file():
        raise FileNotFoundError(
            f"NISQA source not found at {repository}. Clone the official "
            "https://github.com/gabrielmittag/NISQA repository there or pass --repo-path."
        )
    repository_text = str(repository)
    if repository_text not in sys.path:
        sys.path.insert(0, repository_text)
    module = importlib.import_module("nisqa.NISQA_model")
    origin = Path(module.__file__).resolve()
    if repository not in origin.parents:
        raise RuntimeError(
            f"A different 'nisqa' package is already imported from {origin}; "
            "start a fresh Python process and retry."
        )
    return module.nisqaModel


@contextlib.contextmanager
def _pytorch_checkpoint_compatibility():
    """Allow the trusted official checkpoint on PyTorch versions defaulting to weights-only."""

    import torch

    original_load = torch.load
    if "weights_only" not in inspect.signature(original_load).parameters:
        yield
        return

    def compatible_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = compatible_load
    try:
        yield
    finally:
        torch.load = original_load


class NISQAPredictor:
    """Batch predictor using NISQA v2.0's official multidimensional weights."""

    def __init__(
        self,
        repository: str | Path = DEFAULT_NISQA_REPOSITORY,
        model_path: str | Path | None = None,
        *,
        device: str = "auto",
        batch_size: int = 10,
        num_workers: int = 0,
        ms_channel: int | None = None,
        model_factory: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.repository = Path(repository).expanduser().resolve()
        self.model_path = (
            Path(model_path).expanduser().resolve()
            if model_path is not None
            else (
                DEFAULT_NISQA_WEIGHTS
                if self.repository == DEFAULT_NISQA_REPOSITORY.resolve()
                else self.repository / "weights" / "nisqa.tar"
            )
        )
        if model_factory is None and not self.model_path.is_file():
            raise FileNotFoundError(
                f"NISQA v2.0 weights not found at {self.model_path}. Use the official "
                "weights/nisqa.tar file (CC BY-NC-SA 4.0)."
            )
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if num_workers < 0:
            raise ValueError("num_workers must not be negative")
        self.device = str(resolve_device(device))
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.ms_channel = ms_channel
        self.model_factory = model_factory

    def score_files(self, files: Sequence[str | Path]) -> pd.DataFrame:
        paths = [Path(path).expanduser().resolve() for path in files]
        if not paths:
            raise ValueError("No files supplied to NISQA")
        _configure_dependency_caches()
        factory = self.model_factory or _official_model_factory(self.repository)

        with tempfile.TemporaryDirectory(prefix="dream-gsr-nisqa-") as temp_dir:
            temp_path = Path(temp_dir)
            input_csv = temp_path / "files.csv"
            pd.DataFrame({"filepath": [str(path) for path in paths]}).to_csv(input_csv, index=False)
            args = {
                "mode": "predict_csv",
                "pretrained_model": str(self.model_path),
                "data_dir": str(temp_path),
                "csv_file": input_csv.name,
                "csv_deg": "filepath",
                "output_dir": None,
                "tr_bs_val": self.batch_size,
                "tr_num_workers": self.num_workers,
                "ms_channel": self.ms_channel,
                "tr_device": self.device,
            }
            with contextlib.redirect_stdout(io.StringIO()), _pytorch_checkpoint_compatibility():
                result = factory(args).predict()

        missing = [column for column in NISQA_COLUMNS if column not in result.columns]
        if missing:
            raise RuntimeError(f"NISQA result is missing columns: {', '.join(missing)}")
        frame = result[["filepath", *NISQA_COLUMNS]].rename(
            columns={"filepath": "filename", **NISQA_COLUMNS}
        )
        return frame.reset_index(drop=True)


def calculate_nisqa_score(
    testset_dir: str | Path,
    nisqa_path: str | Path = DEFAULT_NISQA_REPOSITORY,
    csv_path: str | Path | None = None,
    json_path: str | Path | None = None,
    *,
    model_path: str | Path | None = None,
    device: str = "auto",
    batch_size: int = 10,
    num_workers: int = 0,
    predictor: NISQAPredictor | None = None,
) -> pd.DataFrame:
    """Score every supported audio file and optionally write CSV/JSON outputs."""

    files = discover_audio_files(testset_dir)
    predictor = predictor or NISQAPredictor(
        nisqa_path,
        model_path,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    frame = predictor.score_files(files)
    summary = {column: finite_mean(frame[column]) for column in NISQA_COLUMNS.values()}
    write_outputs(
        frame, summary, csv_path=csv_path, json_path=json_path, default_stem="_nisqa"
    )
    if csv_path is None and json_path is None:
        print(f"NISQA_MOS: {summary['NISQA_MOS']:.3f}")
    return frame


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate audio with official NISQA v2.0")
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
        help="Write _nisqa.csv/_nisqa.json into this directory (e.g. sibling eval/)",
    )
    parser.add_argument("--json-path", default=None, help="Aggregate JSON output")
    parser.add_argument("--repo-path", default=str(DEFAULT_NISQA_REPOSITORY))
    parser.add_argument("--model-path", default=None, help="Defaults to the shared checkpoint root; custom --repo-path uses <repo>/weights/nisqa.tar")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "npu", "npu:0"), default="auto")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    csv_path = args.csv_path
    if csv_path is None and args.output_dir is not None:
        csv_path = str(Path(args.output_dir).expanduser()) + "/"
    calculate_nisqa_score(
        args.testset_dir,
        args.repo_path,
        csv_path,
        args.json_path,
        model_path=args.model_path,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
