"""URGENT 2026 Track 1 RawNet3 speaker-similarity evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from evaluation._espnet_model import load_local_espnet_model_arguments
from enhance_dream.device import resolve_device


TARGET_SAMPLE_RATE = 16_000
_LOCAL_MODEL = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/voxcelebs12_rawnet3")
DEFAULT_MODEL_TAG = str(_LOCAL_MODEL) if _LOCAL_MODEL.is_dir() else "espnet/voxcelebs12_rawnet3"
OFFICIAL_SOURCE_COMMIT = "b1dc3ad1e86419ff0bd666f455bda7936bff0e9a"


@dataclass(frozen=True)
class SpeakerPair:
    utt_id: str
    reference_path: Path
    enhanced_path: Path


def _read_reference_scp(path_value: str | Path) -> dict[str, Path]:
    path = Path(path_value).expanduser().resolve()
    references: dict[str, Path] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.strip().split()
            if len(fields) != 2:
                raise ValueError(
                    f"Expected '<utt_id> <audio_path>' at {path}:{line_number}; "
                    "audio paths containing whitespace are not supported"
                )
            uid, audio_path = fields
            # Match the official script: a later duplicate reference ID wins.
            references[uid] = Path(audio_path).expanduser().resolve()
    return references


def load_speaker_pairs(
    reference_scp: str | Path,
    enhanced_scp: str | Path,
) -> list[SpeakerPair]:
    """Join clean/enhanced SCPs by ID while preserving enhanced-SCP order."""

    references = _read_reference_scp(reference_scp)
    enhanced_path = Path(enhanced_scp).expanduser().resolve()
    pairs: list[SpeakerPair] = []
    with enhanced_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.strip().split()
            if len(fields) != 2:
                raise ValueError(
                    f"Expected '<utt_id> <audio_path>' at "
                    f"{enhanced_path}:{line_number}; audio paths containing "
                    "whitespace are not supported"
                )
            uid, audio_path = fields
            if uid not in references:
                raise KeyError(f"Enhanced audio ID is missing from reference SCP: {uid}")
            reference = references[uid]
            enhanced = Path(audio_path).expanduser().resolve()
            if not reference.is_file():
                raise FileNotFoundError(f"Reference audio does not exist: {reference}")
            if not enhanced.is_file():
                raise FileNotFoundError(f"Enhanced audio does not exist: {enhanced}")
            pairs.append(SpeakerPair(uid, reference, enhanced))
    if not pairs:
        raise ValueError(f"Enhanced audio SCP is empty: {enhanced_path}")
    return pairs


def select_job(
    pairs: list[SpeakerPair], *, num_splits: int = 1, job: int = 1
) -> list[SpeakerPair]:
    """Use the official contiguous split calculation."""

    size = len(pairs)
    if not 1 <= job <= num_splits <= size:
        raise ValueError(f"Expected 1 <= job <= num_splits <= {size}")
    interval = size // num_splits
    start = (job - 1) * interval
    end = size if job == num_splits else start + interval
    return pairs[start:end]


def _to_mono(waveform: np.ndarray) -> np.ndarray:
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        return np.mean(audio, axis=1, dtype=np.float32)
    raise ValueError(f"Expected mono or multi-channel audio, got shape {audio.shape}")


def align_enhanced_to_reference(
    reference: np.ndarray,
    reference_sample_rate: int,
    enhanced: np.ndarray,
    enhanced_sample_rate: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Align enhanced audio onto the clean reference in memory.

    Restoration outputs in this project use a fixed sample rate, while URGENT
    clean speech keeps each utterance's original rate and length. Official
    RawNet3 scoring then requires identical rate, length, and mono layout, so
    enhanced audio is resampled with ``soxr`` and padded or cropped to the
    reference before the shared 16 kHz embedding pass. Nothing is written to
    disk.
    """

    reference = _to_mono(reference)
    enhanced = _to_mono(enhanced)
    if int(enhanced_sample_rate) != int(reference_sample_rate):
        import soxr

        enhanced = np.asarray(
            soxr.resample(enhanced, enhanced_sample_rate, reference_sample_rate),
            dtype=np.float32,
        )
    target = int(reference.shape[0])
    current = int(enhanced.shape[0])
    if current < target:
        enhanced = np.pad(enhanced, (0, target - current))
    elif current > target:
        enhanced = enhanced[:target]
    return reference, enhanced, int(reference_sample_rate)


def speaker_similarity_metric(
    model: Any,
    reference: np.ndarray,
    enhanced: np.ndarray,
    sample_rate: int,
    *,
    torch_module: Any | None = None,
) -> float:
    """Compute RawNet3 embedding cosine similarity like the official script."""

    if sample_rate != TARGET_SAMPLE_RATE:
        import soxr

        reference = soxr.resample(reference, sample_rate, TARGET_SAMPLE_RATE)
        enhanced = soxr.resample(enhanced, sample_rate, TARGET_SAMPLE_RATE)
    if torch_module is None:
        import torch as torch_module

    with torch_module.no_grad():
        reference_embedding = model(reference)
        enhanced_embedding = model(enhanced)
        return torch_module.cosine_similarity(
            reference_embedding,
            enhanced_embedding,
            dim=-1,
        ).item()


class RawNet3SpeakerSimilarity:
    """Load the official ESPnet RawNet3 model and score aligned audio pairs."""

    def __init__(
        self,
        *,
        model_tag: str = DEFAULT_MODEL_TAG,
        device: str = "auto",
        model: Any | None = None,
    ) -> None:
        import torch

        device = str(resolve_device(device))
        if model is None:
            try:
                from espnet2.bin.spk_inference import Speech2Embedding
            except ImportError as exc:
                raise RuntimeError(
                    "RawNet3 SpkSim requires ESPnet. Run this command in the "
                    "dedicated ESPnet evaluation image."
                ) from exc
            model_path = Path(model_tag).expanduser()
            if model_path.is_dir():
                model_tag = str(model_path.resolve())
                model = Speech2Embedding(
                    **load_local_espnet_model_arguments(model_path),
                    device=device,
                )
            else:
                model = Speech2Embedding.from_pretrained(
                    model_tag=model_tag,
                    device=device,
                )
        model.spk_model.eval()
        self.torch = torch
        self.model = model
        self.model_tag = model_tag
        self.device = device

    def score_pair(
        self,
        reference_path: str | Path,
        enhanced_path: str | Path,
    ) -> float:
        import soundfile as sf

        reference, sample_rate = sf.read(str(reference_path), dtype="float32")
        enhanced, enhanced_sample_rate = sf.read(str(enhanced_path), dtype="float32")
        reference, enhanced, sample_rate = align_enhanced_to_reference(
            reference,
            sample_rate,
            enhanced,
            enhanced_sample_rate,
        )
        return speaker_similarity_metric(
            self.model,
            reference,
            enhanced,
            sample_rate,
            torch_module=self.torch,
        )


def write_spksim_outputs(
    rows: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    suffix: str = "",
    write_summary: bool = True,
) -> dict[str, Any] | None:
    """Write official-compatible SCP/results and project-friendly CSV/JSON."""

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"SpeakerSimilarity{suffix}.scp").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in rows:
            handle.write(f"{row['utt_id']} {row['SpkSim']}\n")

    with (output / f"urgent2026_spksim{suffix}.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "utt_id",
                "reference_path",
                "enhanced_path",
                "SpkSim",
                "model_tag",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)

    if not write_summary:
        return None
    mean_score = float(np.nanmean([row["SpkSim"] for row in rows]))
    summary = {
        "SpkSim": mean_score,
        "num_utterances": len(rows),
        "model_tag": rows[0]["model_tag"],
        "official_source_commit": OFFICIAL_SOURCE_COMMIT,
    }
    with (output / "urgent2026_spksim.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    with (output / "RESULTS.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"SpeakerSimilarity: {mean_score:.4f}\n")
    return summary


def calculate_urgent2026_spksim(
    reference_scp: str | Path,
    enhanced_scp: str | Path,
    output_dir: str | Path,
    *,
    model_tag: str = DEFAULT_MODEL_TAG,
    device: str = "auto",
    num_splits: int = 1,
    job: int = 1,
    predictor: RawNet3SpeakerSimilarity | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Score every paired utterance and write URGENT-compatible outputs."""

    pairs = load_speaker_pairs(reference_scp, enhanced_scp)
    selected = select_job(pairs, num_splits=num_splits, job=job)
    print(
        f"[Job {job}/{num_splits}] Processing ({len(selected)}/{len(pairs)}) samples",
        flush=True,
    )
    predictor = predictor or RawNet3SpeakerSimilarity(
        model_tag=model_tag,
        device=device,
    )
    rows: list[dict[str, Any]] = []
    for pair in selected:
        rows.append(
            {
                "utt_id": pair.utt_id,
                "reference_path": str(pair.reference_path),
                "enhanced_path": str(pair.enhanced_path),
                "SpkSim": predictor.score_pair(
                    pair.reference_path,
                    pair.enhanced_path,
                ),
                "model_tag": predictor.model_tag,
            }
        )
    suffix = "" if num_splits == job == 1 else f".{job}"
    summary = write_spksim_outputs(
        rows,
        output_dir,
        suffix=suffix,
        write_summary=num_splits == job == 1,
    )
    return rows, summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="URGENT 2026 RawNet3 speaker-similarity evaluation"
    )
    parser.add_argument("--ref-scp", "--ref_scp", required=True)
    parser.add_argument("--enhanced-scp", "--inf_scp", required=True)
    parser.add_argument("--output-dir", "--output_dir", required=True)
    parser.add_argument("--model-tag", default=DEFAULT_MODEL_TAG)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "npu", "npu:0"), default="auto")
    parser.add_argument("--num-splits", "--nsplits", type=int, default=1)
    parser.add_argument("--job", type=int, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any] | None:
    args = _build_parser().parse_args(argv)
    _, summary = calculate_urgent2026_spksim(
        args.ref_scp,
        args.enhanced_scp,
        args.output_dir,
        model_tag=args.model_tag,
        device=args.device,
        num_splits=args.num_splits,
        job=args.job,
    )
    if summary is not None:
        print(f"SpkSim={summary['SpkSim']:.4f}", flush=True)
    return summary


if __name__ == "__main__":
    main()
