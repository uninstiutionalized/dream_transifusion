#!/usr/bin/env python3
"""Score the three ASRU-2019 CodeSwitch ASR transcript caches.

The official URGENT cleaner is retained, but its WER is unsuitable as the
only CodeSwitch number because references contain space-separated Chinese
characters while OWSM emits an unspaced Chinese string. This script adds
mixed token/character scores and English-only scores.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence


ASCII_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> dict[str, int]:
    rows = list(range(len(hypothesis) + 1))
    back: list[list[int]] = []
    for ref_item in reference:
        current = [len(back) + 1]
        for col, hyp_item in enumerate(hypothesis, 1):
            if ref_item == hyp_item:
                current.append(rows[col - 1])
            else:
                current.append(min(rows[col] + 1, current[-1] + 1, rows[col - 1] + 1))
        back.append(current)
        rows = current
    # Reconstruct operation totals from the dynamic-programming table.
    i, j = len(reference), len(hypothesis)
    counts = {key: 0 for key in ("delete", "insert", "replace", "equal")}
    while i or j:
        if i and j and reference[i - 1] == hypothesis[j - 1] and back[i - 1][j] == back[i - 1][j - 1]:
            counts["equal"] += 1
            i -= 1
            j -= 1
        elif i and j and back[i - 1][j - 1] <= min(back[i - 1][j], rows[j] if i == len(back) else back[i - 1][j]):
            # Diagonal substitution. The comparison above is intentionally
            # permissive around the final row; the candidate cost check below
            # handles ties deterministically.
            diag = back[i - 2][j - 1] if i >= 2 else (j - 1)
            if i == 1:
                diag = j - 1
            if back[i - 1][j] >= diag and (j == 0 or back[i - 1][j - 1] >= diag):
                counts["replace"] += 1
                i -= 1
                j -= 1
                continue
        if i and (not j or back[i - 1][j] <= (back[i][j - 1] if j else 10**9)):
            counts["delete"] += 1
            i -= 1
        elif j:
            counts["insert"] += 1
            j -= 1
        else:
            counts["replace"] += 1
            i -= 1
    return counts


def _edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> tuple[int, dict[str, int]]:
    # A compact, unambiguous implementation used for all metrics. The helper
    # above is retained only for readability in generated reports; this path
    # computes the minimum edit distance and backtracks with stable tie order.
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
            )
    i, j = n, m
    counts = {key: 0 for key in ("delete", "insert", "replace", "equal")}
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            counts["equal" if reference[i - 1] == hypothesis[j - 1] else "replace"] += 1
            i -= 1
            j -= 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            counts["delete"] += 1
            i -= 1
        else:
            counts["insert"] += 1
            j -= 1
    return dp[n][m], counts


def _rate(counts: dict[str, int], denominator: int) -> float | None:
    if denominator == 0:
        return None
    return (counts["delete"] + counts["insert"] + counts["replace"]) / denominator


def tokenize_reference(text: str) -> list[tuple[str, str]]:
    output: list[tuple[str, str]] = []
    for token in text.split():
        match = ASCII_WORD.fullmatch(token)
        if match:
            output.append(("en", token.upper()))
        else:
            output.extend(("zh", char) for char in token if CJK.fullmatch(char))
    return output


def tokenize_hypothesis(text: str) -> list[tuple[str, str]]:
    output: list[tuple[str, str]] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isascii() and char.isalpha():
            end = index + 1
            while end < len(text) and text[end].isascii() and (text[end].isalpha() or text[end] in "'-"):
                end += 1
            output.append(("en", text[index:end].upper()))
            index = end
        elif CJK.fullmatch(char):
            output.append(("zh", char))
            index += 1
        else:
            index += 1
    return output


def load_records(directory: Path) -> list[dict[str, Any]]:
    paths = sorted(directory.glob("transcripts.[1-4].jsonl"))
    if len(paths) != 4:
        raise FileNotFoundError(f"expected four transcript shards in {directory}")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["utt_id"] in seen:
                raise ValueError(f"duplicate ID {row['utt_id']}")
            seen.add(row["utt_id"])
            records.append(row)
    if len(records) != 1000:
        raise ValueError(f"expected 1000 records in {directory}, got {len(records)}")
    return records


def score_directory(directory: Path) -> dict[str, Any]:
    records = load_records(directory)
    totals = {
        name: {key: 0 for key in ("delete", "insert", "replace", "equal")}
        for name in ("mixed_token", "mixed_char", "zh_char", "en_word")
    }
    rows: list[dict[str, Any]] = []
    for row in records:
        ref = tokenize_reference(str(row["reference"]))
        hyp = tokenize_hypothesis(str(row["hypothesis"]))
        streams = {
            "mixed_token": ([f"{kind}:{token}" for kind, token in ref], [f"{kind}:{token}" for kind, token in hyp]),
            "mixed_char": ([token for _, token in ref for token in token], [token for _, token in hyp for token in token]),
            "zh_char": ([token for kind, token in ref if kind == "zh"], [token for kind, token in hyp if kind == "zh"]),
            "en_word": ([token for kind, token in ref if kind == "en"], [token for kind, token in hyp if kind == "en"]),
        }
        per_row: dict[str, Any] = {"utt_id": row["utt_id"], "reference": row["reference"], "hypothesis": row["hypothesis"]}
        for name, (ref_stream, hyp_stream) in streams.items():
            _, counts = _edit_distance(ref_stream, hyp_stream)
            for key in totals[name]:
                totals[name][key] += counts[key]
            denominator = len(ref_stream)
            per_row[f"{name}_error_rate"] = _rate(counts, denominator)
        ref_en = [token for kind, token in ref if kind == "en"]
        hyp_en = [token for kind, token in hyp if kind == "en"]
        per_row["english_word_count"] = len(ref_en)
        per_row["english_exact_sentence"] = bool(ref_en) and ref_en == hyp_en
        rows.append(per_row)

    summary: dict[str, Any] = {"num_utterances": len(records), "counts": totals}
    for name, counts in totals.items():
        denominator = counts["delete"] + counts["replace"] + counts["equal"]
        summary[f"{name}_error_rate"] = _rate(counts, denominator)
        summary[f"{name}_accuracy"] = None if denominator == 0 else 1.0 - summary[f"{name}_error_rate"]
    en_rows = [row for row in rows if row["english_word_count"] > 0]
    summary["english_exact_sentence_rate"] = sum(row["english_exact_sentence"] for row in en_rows) / max(1, len(en_rows))
    official = directory / "urgent2026_metrics.json"
    if official.is_file():
        summary["official_urgent2026"] = json.loads(official.read_text(encoding="utf-8"))
    (directory / "codeswitch_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (directory / "codeswitch_per_utt.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/codeswitch_asru2019_timuse"))
    args = parser.parse_args()
    outputs = {}
    for name in ("raw_asr", "gsr_clean_asr", "gsr_degraded_asr"):
        outputs[name] = score_directory(args.root / name)
    (args.root / "codeswitch_comparison.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, summary in outputs.items():
        print(
            f"{name}: mixedCER={summary['mixed_char_error_rate']:.4f} "
            f"mixedWER={summary['mixed_token_error_rate']:.4f} "
            f"zhCER={summary['zh_char_error_rate']:.4f} "
            f"enWER={summary['en_word_error_rate']:.4f} "
            f"enExact={summary['english_exact_sentence_rate']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
