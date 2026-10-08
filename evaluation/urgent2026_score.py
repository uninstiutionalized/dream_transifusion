"""Offline WER/CER/CAcc scoring compatible with URGENT 2026 Track 1."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


METRICS = ("WER", "CER")
EDIT_OPERATIONS = ("delete", "insert", "replace", "equal")

Opcode = tuple[str, int, int, int, int]
OpcodeFunction = Callable[[Sequence[str], Sequence[str]], Iterable[Opcode]]
Cleaner = Callable[[str], str]


def load_transcript_cache(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Load one or more transcript JSONL files in the supplied order."""

    records: list[dict[str, Any]] = []
    required = {"utt_id", "reference", "hypothesis", "language_id", "audio_path"}
    seen: set[str] = set()
    for path_value in paths:
        path = Path(path_value).expanduser().resolve()
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"Expected a JSON object at {path}:{line_number}")
                missing = required.difference(record)
                if missing:
                    names = ", ".join(sorted(missing))
                    raise ValueError(f"Missing {names} at {path}:{line_number}")
                uid = str(record["utt_id"])
                if uid in seen:
                    raise ValueError(f"Duplicate utterance ID across transcript caches: {uid}")
                seen.add(uid)
                records.append(record)
    if not records:
        raise ValueError("Transcript cache contains no scoreable utterances")
    return records


def _official_opcode_function() -> OpcodeFunction:
    try:
        from Levenshtein import opcodes
    except ImportError as exc:
        raise RuntimeError(
            "URGENT scoring requires python-Levenshtein. Run this command in the "
            "dedicated ESPnet evaluation image."
        ) from exc
    return opcodes


def _official_text_cleaner() -> Cleaner:
    try:
        from espnet2.text.cleaner import TextCleaner
    except ImportError as exc:
        raise RuntimeError(
            "URGENT scoring requires ESPnet TextCleaner('whisper_basic'). Run this "
            "command in the dedicated ESPnet evaluation image."
        ) from exc
    return TextCleaner("whisper_basic")


def count_edit_operations(
    reference: Sequence[str],
    hypothesis: Sequence[str],
    *,
    opcode_function: OpcodeFunction | None = None,
) -> dict[str, int]:
    """Count edits using the same span rules as the official URGENT script."""

    opcode_function = opcode_function or _official_opcode_function()
    counts = {operation: 0 for operation in EDIT_OPERATIONS}
    for operation, ref_start, ref_end, hyp_start, hyp_end in opcode_function(
        reference, hypothesis
    ):
        if operation not in counts:
            raise ValueError(f"Unsupported Levenshtein operation: {operation}")
        # Insertions consume hypothesis tokens. All other operations consume
        # reference tokens, exactly as in calculate_wer.py.
        width = hyp_end - hyp_start if operation == "insert" else ref_end - ref_start
        counts[operation] += width

    reference_total = counts["delete"] + counts["replace"] + counts["equal"]
    hypothesis_total = counts["insert"] + counts["replace"] + counts["equal"]
    if reference_total != len(reference):
        raise AssertionError((reference_total, len(reference)))
    if hypothesis_total != len(hypothesis):
        raise AssertionError((hypothesis_total, len(hypothesis)))
    return counts


def _error_rate(counts: dict[str, int]) -> float | None:
    denominator = counts["replace"] + counts["delete"] + counts["equal"]
    if denominator == 0:
        return None
    numerator = counts["replace"] + counts["delete"] + counts["insert"]
    return numerator / denominator


def score_transcripts(
    records: Iterable[dict[str, Any]],
    *,
    cleaner: Cleaner | None = None,
    opcode_function: OpcodeFunction | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize cached transcripts and compute utterance/corpus edit counts."""

    cleaner = cleaner or _official_text_cleaner()
    opcode_function = opcode_function or _official_opcode_function()
    totals = {
        metric: {operation: 0 for operation in EDIT_OPERATIONS} for metric in METRICS
    }
    scored: list[dict[str, Any]] = []

    for record in records:
        if record["reference"] == "<not-available>":
            # Transcript generation normally omits these, but preserve official
            # behavior if a hand-written cache contains one.
            continue
        reference = cleaner(str(record["reference"]))
        hypothesis = cleaner(str(record["hypothesis"]))
        tokenizations = {
            "WER": (reference.split(), hypothesis.split()),
            # Official CER iterates over the normalized strings directly. Spaces
            # and every other Python Unicode code point therefore count as tokens.
            "CER": (list(reference), list(hypothesis)),
        }
        metric_counts: dict[str, dict[str, int]] = {}
        metric_rates: dict[str, float | None] = {}
        for metric, (reference_tokens, hypothesis_tokens) in tokenizations.items():
            counts = count_edit_operations(
                reference_tokens,
                hypothesis_tokens,
                opcode_function=opcode_function,
            )
            metric_counts[metric] = counts
            metric_rates[metric] = _error_rate(counts)
            for operation in EDIT_OPERATIONS:
                totals[metric][operation] += counts[operation]

        scored.append(
            {
                **record,
                "normalized_reference": reference,
                "normalized_hypothesis": hypothesis,
                "counts": metric_counts,
                "WER": metric_rates["WER"],
                "CER": metric_rates["CER"],
            }
        )

    if not scored:
        raise ValueError("No utterances with available references were found")
    corpus_rates = {metric: _error_rate(totals[metric]) for metric in METRICS}
    if corpus_rates["WER"] is None or corpus_rates["CER"] is None:
        raise ValueError("Corpus reference contains no scoreable words or characters")
    summary = {
        "WER": corpus_rates["WER"],
        "CER": corpus_rates["CER"],
        # Do not clamp: insertions can make CER > 1 and CAcc negative.
        "CAcc": 1.0 - corpus_rates["CER"],
        "counts": totals,
        "num_utterances": len(scored),
    }
    return scored, summary


def _official_metric_payload(row: dict[str, Any], metric: str) -> dict[str, Any]:
    if metric == "WER":
        reference: Any = row["normalized_reference"]
        hypothesis: Any = row["normalized_hypothesis"]
    else:
        reference = list(row["normalized_reference"])
        hypothesis = list(row["normalized_hypothesis"])
    return {
        "hyp_text": hypothesis,
        "ref_text": reference,
        **row["counts"][metric],
    }


def write_scoring_outputs(
    scored: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: str | Path,
) -> None:
    """Write official-compatible SCP/results plus cache-friendly CSV/JSON files."""

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    writers = {
        metric: (output / f"{metric}.scp").open("w", encoding="utf-8")
        for metric in METRICS
    }
    reference_writer = (output / "reference.normalized.scp").open("w", encoding="utf-8")
    hypothesis_writer = (output / "hypothesis.normalized.scp").open("w", encoding="utf-8")
    try:
        for row in scored:
            uid = row["utt_id"]
            for metric in METRICS:
                payload = json.dumps(_official_metric_payload(row, metric), ensure_ascii=False)
                writers[metric].write(f"{uid} {payload}\n")
            reference_writer.write(
                f"{uid} {json.dumps(row['normalized_reference'], ensure_ascii=False)}\n"
            )
            hypothesis_writer.write(
                f"{uid} {json.dumps(row['normalized_hypothesis'], ensure_ascii=False)}\n"
            )
    finally:
        for writer in writers.values():
            writer.close()
        reference_writer.close()
        hypothesis_writer.close()

    columns = [
        "utt_id",
        "audio_path",
        "language_id",
        "normalized_reference",
        "normalized_hypothesis",
        "WER",
        "CER",
        *[
            f"{metric}_{operation}"
            for metric in METRICS
            for operation in EDIT_OPERATIONS
        ],
    ]
    with (output / "urgent2026_per_utt.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in scored:
            flat = {column: row.get(column) for column in columns}
            for metric in METRICS:
                for operation in EDIT_OPERATIONS:
                    flat[f"{metric}_{operation}"] = row["counts"][metric][operation]
            writer.writerow(flat)

    with (output / "urgent2026_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    with (output / "RESULTS.txt").open("w", encoding="utf-8") as handle:
        for metric in METRICS:
            handle.write(f"{metric}: {summary[metric]:.4f}\n")
            for operation in EDIT_OPERATIONS:
                handle.write(f"    {operation}: {summary['counts'][metric][operation]}\n")
        handle.write(f"CAcc: {summary['CAcc']:.4f}\n")


def score_transcript_caches(
    cache_paths: Iterable[str | Path],
    output_dir: str | Path,
    *,
    cleaner: Cleaner | None = None,
    opcode_function: OpcodeFunction | None = None,
) -> dict[str, Any]:
    """Score cached OWSM hypotheses without repeating ASR inference."""

    records = load_transcript_cache(cache_paths)
    scored, summary = score_transcripts(
        records,
        cleaner=cleaner,
        opcode_function=opcode_function,
    )
    write_scoring_outputs(scored, summary, output_dir)
    return summary
