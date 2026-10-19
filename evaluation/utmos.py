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
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import soundfile as sf

from evaluation._quality_utils import discover_audio_files, finite_mean, write_outputs
from enhance_dream.device import resolve_device


UTMOS_HUB_REPOSITORY = "tarepan/SpeechMOS:v1.2.0"
UTMOS_HUB_MODEL = "utmos22_strong"


def _resolve_device(torch: Any, device: str) -> str:
    del torch
    return str(resolve_device(device))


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

    @staticmethod
    def _read_audio(audio_path: str | Path) -> tuple[np.ndarray, int]:
        try:
            audio, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
            audio = np.mean(audio, axis=1, dtype=np.float32)
        except Exception:
            # SoundFile cannot decode the MP3 files used by the Common Voice
            # inventory. Decode through ffmpeg and use a fixed rate so files
            # can be batched with other MP3s.
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(audio_path), "-f", "f32le",
                 "-ac", "1", "-ar", "16000", "pipe:1"],
                check=True,
                stdout=subprocess.PIPE,
            )
            audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            sample_rate = 16000
        if audio.size == 0:
            raise ValueError(f"Empty audio file: {audio_path}")
        return np.asarray(audio, dtype=np.float32), int(sample_rate)

    @staticmethod
    def _conv_length(length: int) -> int:
        # UTMOS's Wav2Vec2 feature extractor has no padding.
        for kernel, stride in ((10, 5), (3, 2), (3, 2), (3, 2),
                               (3, 2), (2, 2), (2, 2)):
            length = (length - kernel) // stride + 1
        return max(0, length)

    def __call__(self, audio_path: str | Path) -> float:
        audio, sample_rate = self._read_audio(audio_path)
        waveform = self.torch.from_numpy(audio).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            score = float(self.model(waveform, int(sample_rate)).reshape(-1)[0].cpu())
        if not math.isfinite(score):
            raise ValueError(f"UTMOS22 returned a non-finite score for {audio_path}")
        return score

    def score_files_batched(
        self, files: Sequence[str | Path], *, batch_size: int = 8
    ) -> pd.DataFrame:
        """Score files in padded batches while masking padded feature frames.

        Files are grouped by decoded sample rate and sorted by waveform length
        to keep padding low.  The feature extractor and Transformer run once
        per batch; the final frame average uses each file's valid Wav2Vec2
        length, so padding cannot contribute to its MOS.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        paths = [Path(path).expanduser().resolve() for path in files]
        loaded = [(path, *self._read_audio(path)) for path in paths]
        # Keep padding within roughly one second.  This preserves the
        # reference score at the end of the bidirectional sequence while
        # still allowing useful NPU batches.
        groups: dict[tuple[int, int], list[tuple[int, Path, np.ndarray]]] = {}
        for index, (path, audio, sample_rate) in enumerate(loaded):
            duration_bucket = len(audio) // max(1, sample_rate)
            groups.setdefault((sample_rate, duration_bucket), []).append((index, path, audio))
        scores: list[float | None] = [None] * len(paths)
        torch = self.torch
        for (sample_rate, _duration_bucket), group in groups.items():
            group.sort(key=lambda item: len(item[2]))
            for start in range(0, len(group), batch_size):
                batch = group[start : start + batch_size]
                try:
                    max_samples = max(len(item[2]) for item in batch)
                    wave = torch.zeros((len(batch), max_samples), dtype=torch.float32, device=self.device)
                    sample_lengths: list[int] = []
                    for row, (_, _, audio) in enumerate(batch):
                        sample_lengths.append(len(audio))
                        wave[row, : len(audio)] = torch.from_numpy(audio).to(self.device)
                    frame_lengths = [self._conv_length(length) for length in sample_lengths]
                    max_frames = max(frame_lengths)
                    frame_mask = torch.arange(max_frames, device=self.device)[None, :] >= torch.tensor(
                        frame_lengths, dtype=torch.long, device=self.device
                    )[:, None]
                    with torch.inference_mode():
                        wav2vec = self.model.wav2vec2
                        features = wav2vec.feature_extractor(wave).transpose(1, 2)
                        features = wav2vec.layer_norm(features)
                        features = wav2vec.post_extract_proj(features)
                        unit_series = wav2vec.encoder(features, padding_mask=frame_mask)
                        bsz, frames, _ = unit_series.size()
                        domain = self.model.domain_emb.unsqueeze(1).expand(bsz, frames, -1)
                        judge = self.model.judge_emb.unsqueeze(1).expand(bsz, frames, -1)
                        cat = torch.cat([unit_series, domain, judge], dim=2)
                        # Pack before the bidirectional LSTM.  Without this,
                        # the reverse direction would read right-padding and
                        # change valid-frame scores for short utterances.
                        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
                        packed = pack_padded_sequence(
                            cat, frame_lengths, batch_first=True, enforce_sorted=False
                        )
                        packed_scores = self.model.projection(self.model.blstm(packed)[0].data).squeeze(-1)
                        frame_scores, _ = pad_packed_sequence(
                            torch.nn.utils.rnn.PackedSequence(
                                packed_scores.unsqueeze(-1), packed.batch_sizes,
                                packed.sorted_indices, packed.unsorted_indices
                            ), batch_first=True, total_length=frames
                        )
                        frame_scores = frame_scores.squeeze(-1)
                        valid = (~frame_mask[:, :frames]).to(frame_scores.dtype)
                        batch_scores = ((frame_scores * valid).sum(dim=1) /
                                        valid.sum(dim=1).clamp_min(1.0)) * 2 + 3
                    for (original_index, _, _), value in zip(batch, batch_scores.detach().cpu().tolist()):
                        value = float(value)
                        if not math.isfinite(value):
                            raise ValueError("UTMOS22 returned a non-finite score")
                        scores[original_index] = value
                except Exception:
                    # A backend may reject a padded batch; preserve correctness
                    # by retrying that small group through the reference path.
                    for original_index, path, _ in batch:
                        scores[original_index] = self(path)
        return pd.DataFrame({"filename": [str(path) for path in paths], "UTMOS": scores})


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
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "npu", "npu:0", "mps"), default="auto")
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
