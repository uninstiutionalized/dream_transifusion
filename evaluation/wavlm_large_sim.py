"""Prepare SURE-Eval WavLM-large speaker-similarity inputs from this repo's SCPs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable, Sequence


AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".sph"}
JSONL_FIELDS = ("key", "prediction_audio", "reference_audio")


def _parse_scp_line(line: str, source: Path, line_number: int) -> tuple[str, str]:
    fields = line.strip().split()
    if len(fields) != 2:
        raise ValueError(
            f"Expected '<utt_id> <audio_path>' at {source}:{line_number}; "
            "audio paths containing whitespace are not supported"
        )
    return fields[0], fields[1]


def _resolve_audio_path(raw_path: str, *, root: Path | None) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = (root if root is not None else Path.cwd()) / path
    return path.resolve()


def read_audio_scp(
    scp_path: str | Path,
    *,
    audio_root: str | Path | None = None,
) -> dict[str, Path]:
    """Read a Kaldi-style SCP, resolving relative paths against ``audio_root``."""

    source = Path(scp_path).expanduser().resolve()
    root = Path(audio_root).expanduser().resolve() if audio_root is not None else None
    records: dict[str, Path] = {}
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            utt_id, audio_path = _parse_scp_line(line, source, line_number)
            records[utt_id] = _resolve_audio_path(audio_path, root=root)
    if not records:
        raise ValueError(f"Audio SCP is empty: {source}")
    return records


def audio_dir_to_records(audio_dir: str | Path) -> dict[str, Path]:
    """Map ``<utt_id>.wav`` filenames in a directory onto utterance IDs."""

    directory = Path(audio_dir).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f"Enhanced audio directory does not exist: {directory}")
    records: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        records[path.stem] = path.resolve()
    if not records:
        raise ValueError(f"No audio files found in {directory}")
    return records


def _ordered_ids(enhanced_scp: str | Path | None, enhanced_records: dict[str, Path]) -> list[str]:
    if enhanced_scp is None:
        return list(enhanced_records)
    source = Path(enhanced_scp).expanduser().resolve()
    ordered: list[str] = []
    seen: set[str] = set()
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            utt_id, _audio_path = _parse_scp_line(line, source, line_number)
            if utt_id in seen:
                continue
            seen.add(utt_id)
            ordered.append(utt_id)
    return ordered


def build_wavlm_sim_pairs(
    *,
    reference_scp: str | Path,
    enhanced_scp: str | Path | None = None,
    enhanced_dir: str | Path | None = None,
    reference_root: str | Path | None = None,
    enhanced_root: str | Path | None = None,
) -> list[dict[str, str]]:
    """Join enhanced audio onto clean-reference audio by utterance ID."""

    if bool(enhanced_scp) == bool(enhanced_dir):
        raise ValueError("exactly one of enhanced_scp or enhanced_dir is required")

    references = read_audio_scp(reference_scp, audio_root=reference_root)
    if enhanced_scp is not None:
        enhanced = read_audio_scp(enhanced_scp, audio_root=enhanced_root)
        ordered_ids = _ordered_ids(enhanced_scp, enhanced)
    else:
        enhanced = audio_dir_to_records(enhanced_dir)
        ordered_ids = list(enhanced)

    pairs: list[dict[str, str]] = []
    for utt_id in ordered_ids:
        if utt_id not in references:
            raise KeyError(f"Enhanced audio ID is missing from reference SCP: {utt_id}")
        if utt_id not in enhanced:
            raise KeyError(f"Enhanced audio ID is missing from enhanced inputs: {utt_id}")
        reference_path = references[utt_id]
        enhanced_path = enhanced[utt_id]
        if not reference_path.is_file():
            raise FileNotFoundError(f"Reference audio does not exist: {reference_path}")
        if not enhanced_path.is_file():
            raise FileNotFoundError(f"Enhanced audio does not exist: {enhanced_path}")
        pairs.append(
            {
                "key": utt_id,
                "prediction_audio": str(enhanced_path),
                "reference_audio": str(reference_path),
            }
        )
    if not pairs:
        raise ValueError("No enhanced/reference pairs were produced")
    return pairs


def write_wavlm_sim_jsonl(pairs: Iterable[dict[str, str]], output_jsonl: str | Path) -> Path:
    output = Path(output_jsonl).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in pairs:
            payload = {field: row[field] for field in JSONL_FIELDS}
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return output


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if not text:
        raise ValueError("SURE-Eval output is empty")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                return parsed
    raise ValueError("Could not find a JSON object in SURE-Eval output")


def summarize_wavlm_sim_output(
    raw_output: str | Path,
    output_dir: str | Path,
    *,
    pairs: Sequence[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Turn SURE-Eval JSON (possibly preceded by a Docker banner) into project files."""

    raw_path = Path(raw_output).expanduser().resolve()
    payload = _extract_json_object(raw_path.read_text(encoding="utf-8"))
    result = payload.get("result")
    if not isinstance(result, dict):
        raise ValueError(f"SURE-Eval payload is missing 'result': {raw_path}")

    keys = [str(key) for key in payload.get("keys", [])]
    per_sample = result.get("per_sample", [])
    if not isinstance(per_sample, list):
        raise ValueError("SURE-Eval result.per_sample must be a list")

    pair_lookup = {row["key"]: row for row in pairs or ()}
    rows: list[dict[str, Any]] = []
    for index, sample in enumerate(per_sample):
        if not isinstance(sample, dict):
            raise ValueError("SURE-Eval per_sample entries must be objects")
        utt_id = keys[index] if index < len(keys) else str(sample.get("key", index))
        pair = pair_lookup.get(utt_id, {})
        score = sample.get("ASV", sample.get("score"))
        rows.append(
            {
                "utt_id": utt_id,
                "prediction_audio": pair.get("prediction_audio", ""),
                "reference_audio": pair.get("reference_audio", ""),
                "WavLM_SpkSim": float(score),
            }
        )

    mean_score = float(result["score"]) if "score" in result else float(
        sum(row["WavLM_SpkSim"] for row in rows) / len(rows)
    )
    summary = {
        "WavLM_SpkSim": mean_score,
        "num_utterances": int(result.get("num_samples", len(rows))),
        "metric": result.get("metric_name", "sim/wavlm-large"),
        "backend": "seed-tts-wavlm-large-cosine",
        "node_id": payload.get("node_id", "scoring/wavlm_large_sim"),
    }

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "wavlm_large_sim.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    with (output / "RESULTS_wavlm_spksim.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"WavLM_SpkSim: {mean_score:.4f}\n")
    with (output / "WavLMSpeakerSimilarity.scp").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(f"{row['utt_id']} {row['WavLM_SpkSim']}\n")
    with (output / "wavlm_large_sim.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("utt_id", "prediction_audio", "reference_audio", "WavLM_SpkSim"),
        )
        writer.writeheader()
        writer.writerows(rows)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert project SCPs to SURE-Eval WavLM-large SIM JSONL"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Write prediction/reference JSONL")
    prepare.add_argument("--ref-scp", required=True)
    prepare.add_argument("--enhanced-scp")
    prepare.add_argument("--enhanced-dir")
    prepare.add_argument("--ref-root", help="Prefix for relative paths in --ref-scp")
    prepare.add_argument("--enhanced-root", help="Prefix for relative paths in --enhanced-scp")
    prepare.add_argument("--output-jsonl", required=True)

    summarize = subparsers.add_parser("summarize", help="Parse SURE-Eval JSON into eval/ files")
    summarize.add_argument("--raw-json", required=True)
    summarize.add_argument("--output-dir", required=True)
    summarize.add_argument("--pairs-jsonl", help="Optional JSONL used to recover audio paths")
    return parser


def _load_pairs_jsonl(path: str | Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with Path(path).expanduser().resolve().open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append({field: str(row[field]) for field in JSONL_FIELDS})
    return rows


def main(argv: Sequence[str] | None = None) -> dict[str, Any] | Path:
    args = _build_parser().parse_args(argv)
    if args.command == "prepare":
        pairs = build_wavlm_sim_pairs(
            reference_scp=args.ref_scp,
            enhanced_scp=args.enhanced_scp,
            enhanced_dir=args.enhanced_dir,
            reference_root=args.ref_root,
            enhanced_root=args.enhanced_root,
        )
        output = write_wavlm_sim_jsonl(pairs, args.output_jsonl)
        print(f"wrote {len(pairs)} pairs to {output}", flush=True)
        return output

    pairs = _load_pairs_jsonl(args.pairs_jsonl) if args.pairs_jsonl else None
    summary = summarize_wavlm_sim_output(args.raw_json, args.output_dir, pairs=pairs)
    print(f"WavLM_SpkSim={summary['WavLM_SpkSim']:.4f}", flush=True)
    return summary


if __name__ == "__main__":
    main()
