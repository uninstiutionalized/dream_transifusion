"""Command-line integration of the URGENT 2026 Track 1 ASR metric."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from evaluation.urgent2026_asr import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_MODEL_TAG,
    generate_transcript_cache,
    load_evaluation_items,
    select_job,
)
from evaluation.urgent2026_score import score_transcript_caches


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--enhanced-scp", required=True, help="<utt_id> <audio_path>")
    parser.add_argument("--text", required=True, help="<utt_id> <reference text>")
    parser.add_argument("--utt2lang", required=True, help="<utt_id> <ISO 639-2 language ID>")


def _add_asr_arguments(parser: argparse.ArgumentParser) -> None:
    # Keep the value open-ended so one local VC task can bind each worker to a
    # different logical Ascend device (for example ``npu:3``). CUDA and CPU
    # aliases remain accepted by resolve_device().
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-tag", default=DEFAULT_MODEL_TAG)
    parser.add_argument("--beam-size", type=int, default=DEFAULT_BEAM_SIZE)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching records already present in the transcript cache",
    )


def _transcribe(args: argparse.Namespace) -> Path:
    items = load_evaluation_items(args.enhanced_scp, args.text, args.utt2lang)
    items = select_job(items, num_splits=args.num_splits, job=args.job)
    cache = Path(args.cache)
    if args.num_splits > 1:
        suffix = cache.suffix or ".jsonl"
        stem = cache.name[: -len(cache.suffix)] if cache.suffix else cache.name
        cache = cache.with_name(f"{stem}.{args.job}{suffix}")
    print(
        f"[Job {args.job}/{args.num_splits}] transcribing {len(items)} utterances "
        f"to {cache}",
        flush=True,
    )
    generate_transcript_cache(
        items,
        cache,
        model_tag=args.model_tag,
        device=args.device,
        beam_size=args.beam_size,
        resume=args.resume,
    )
    return cache


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="URGENT 2026 Track 1 OWSM WER/CER/CAcc evaluation"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    transcribe = subparsers.add_parser("transcribe", help="Run OWSM and cache hypotheses")
    _add_input_arguments(transcribe)
    _add_asr_arguments(transcribe)
    transcribe.add_argument("--cache", required=True, help="Transcript JSONL output")
    transcribe.add_argument("--num-splits", type=int, default=1)
    transcribe.add_argument("--job", type=int, default=1)

    score = subparsers.add_parser("score", help="Score cached hypotheses without ASR")
    score.add_argument("--cache", required=True, nargs="+", help="Transcript JSONL file(s)")
    score.add_argument("--output-dir", required=True)

    run = subparsers.add_parser("run", help="Transcribe and score in one process")
    _add_input_arguments(run)
    _add_asr_arguments(run)
    run.add_argument("--cache", required=True, help="Transcript JSONL output")
    run.add_argument("--output-dir", required=True)
    run.set_defaults(num_splits=1, job=1)
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any] | None:
    args = _build_parser().parse_args(argv)
    if args.command == "transcribe":
        _transcribe(args)
        return None
    if args.command == "score":
        summary = score_transcript_caches(args.cache, args.output_dir)
    else:
        cache = _transcribe(args)
        summary = score_transcript_caches([cache], args.output_dir)
    print(
        f"WER={summary['WER']:.4f} CER={summary['CER']:.4f} "
        f"CAcc={summary['CAcc']:.4f}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    main()
