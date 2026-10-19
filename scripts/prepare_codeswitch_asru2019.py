#!/usr/bin/env python3
"""Prepare a reproducible CodeSwitch ASRU-2019 evaluation subset.

The script creates one shared 1,000-utterance manifest for three paths:

  raw audio -> OWSM
  raw audio -> Dream-GSR -> OWSM
  Stage-2 degraded audio -> Dream-GSR -> OWSM

Stage-2 degradation is built from the same pools and policy used by the
16-kHz Dream training run.  The degradation plan is deterministic per
utterance, so an interrupted preparation can be resumed safely.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from online_degrade_pairs import build_degrader, build_weighted_file_pool


DEFAULT_BENCH = Path(
    "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/bench/ASRU2019_CodeSwitching"
)
DEFAULT_RUN_CONFIG = ROOT / "runs" / "train_s3_sense_16k_whisper_layerweighted_lora64_stage2" / "config.json"
DEFAULT_OUTPUT = ROOT / "runs" / "codeswitch_asru2019_timuse"
DEFAULT_SEED = 20261017
TARGET_SAMPLE_RATE = 16000
TARGET_COUNT = 1000


def _resolve_repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    candidate = (ROOT / path).resolve()
    return candidate if candidate.exists() else path.resolve()


def _parse_text(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split(maxsplit=1)
            if len(fields) != 2:
                raise ValueError(f"invalid reference line {path}:{line_no}")
            rows[fields[0]] = fields[1]
    return rows


def _english_word_count(text: str) -> int:
    # References use Chinese characters separated by spaces and uppercase
    # English words.  Keep the rule explicit so selection is independent of
    # locale or tokenizer versions.
    return sum(bool(re.fullmatch(r"[A-Za-z][A-Za-z'-]*", token)) for token in text.split())


def _stratum(count: int) -> str:
    if count <= 1:
        return "en_1"
    if count == 2:
        return "en_2"
    if count == 3:
        return "en_3"
    return "en_4plus"


def _allocate_counts(groups: dict[str, list[str]], total: int) -> dict[str, int]:
    if total > sum(len(items) for items in groups.values()):
        raise ValueError(f"requested {total} items, only {sum(map(len, groups.values()))} available")
    # Proportional stratification preserves the corpus distribution while
    # ensuring every non-empty English-word stratum participates.
    sizes = {key: len(items) for key, items in groups.items() if items}
    raw = {key: total * size / sum(sizes.values()) for key, size in sizes.items()}
    counts = {key: min(sizes[key], int(raw[key])) for key in sizes}
    for key in sorted(sizes, key=lambda item: (-(raw[item] - int(raw[item])), item)):
        if sum(counts.values()) >= total:
            break
        if counts[key] < sizes[key]:
            counts[key] += 1
    # A tiny subset can round a stratum to zero.  Give each non-empty stratum
    # one item first, then take the remainder proportionally.
    for key in sorted(sizes):
        if total >= len(sizes) and counts[key] == 0:
            counts[key] = 1
    while sum(counts.values()) > total:
        key = max((k for k in counts if counts[k] > 1), key=lambda k: counts[k])
        counts[key] -= 1
    while sum(counts.values()) < total:
        key = max((k for k in sizes if counts[k] < sizes[k]), key=lambda k: sizes[k] - counts[k])
        counts[key] += 1
    return counts


def _load_wave(path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError(f"expected non-empty mono/stereo waveform: {path}")
    return np.asarray(audio, dtype=np.float32), int(sample_rate)


def _normalise_for_training(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return audio / max(peak, 1e-8)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _write_kaldi_manifests(output: Path, rows: list[dict[str, Any]]) -> None:
    manifests = output / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    with (manifests / "selected_ids.txt").open("w", encoding="utf-8") as ids, \
         (manifests / "text").open("w", encoding="utf-8") as text, \
         (manifests / "utt2lang").open("w", encoding="utf-8") as langs, \
         (manifests / "wav.scp").open("w", encoding="utf-8") as wav_scp:
        for row in rows:
            uid = row["utt_id"]
            ids.write(uid + "\n")
            text.write(f"{uid}\t{row['reference']}\n")
            # The benchmark is Chinese-English code switching.  Use the same
            # zho prompt for all three inputs so ASR differences are acoustic.
            langs.write(f"{uid} zho\n")
            wav_scp.write(f"{uid} {row['raw_path']}\n")

    if all("degraded_path" in row for row in rows):
        degraded_scp = manifests / "degraded.wav.scp"
        with degraded_scp.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(f"{row['utt_id']} {row['degraded_path']}\n")


def _load_run_args(config_path: Path) -> argparse.Namespace:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    args = argparse.Namespace(**raw)
    for key in ("degradation_config",):
        value = getattr(args, key, None)
        if value:
            setattr(args, key, str(_resolve_repo_path(value)))
    for key in ("noise_sources", "rir_sources"):
        specs = []
        for item in getattr(args, key, None) or []:
            spec = copy.deepcopy(item)
            if spec.get("filelist"):
                spec["filelist"] = str(_resolve_repo_path(spec["filelist"]))
            specs.append(spec)
        setattr(args, key, specs)
    # build_degrader reads these legacy fields even when pools are supplied.
    for key, default in {
        "audio_channels": 1,
        "noise_audio": None,
        "rir_audio": None,
        "reverb_loudness_match": True,
        "packet_duration_ms": 20,
        "packet_fade_ms": 1.0,
        "microphone_highpass_cutoffs": (60, 100, 150, 250),
        "microphone_lowpass_cutoffs": (3500, 5000, 8000, 12000, 16000),
        "seed": 42,
    }.items():
        if not hasattr(args, key):
            setattr(args, key, default)
    return args


def _prepare_degrader(run_config: Path):
    args = _load_run_args(run_config)
    noise_pool = build_weighted_file_pool(args.noise_sources, filter_rir_names=False)
    rir_pool = build_weighted_file_pool(args.rir_sources, filter_rir_names=True)
    degrader = build_degrader(args, noise_pool=noise_pool, rir_pool=rir_pool, deterministic=True)
    return args, degrader, noise_pool, rir_pool


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCH)
    parser.add_argument("--run-config", type=Path, default=DEFAULT_RUN_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=TARGET_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    cli = _parse_args()
    benchmark = cli.benchmark_dir.expanduser().resolve()
    output = cli.output_dir.expanduser().resolve()
    text_path = benchmark / "ASRU_test-text.txt"
    audio_dir = benchmark / "asru-cs-test"
    if not text_path.is_file() or not audio_dir.is_dir():
        raise FileNotFoundError(f"expected {text_path} and {audio_dir}")
    references = _parse_text(text_path)
    # ASRU references intentionally use the filename, including ``.wav``, as
    # the utterance key.  Keep that key unchanged for Kaldi manifests.
    audio_by_id = {path.name: path.resolve() for path in sorted(audio_dir.glob("*.wav"))}
    missing = sorted(set(references) - set(audio_by_id))
    if missing:
        raise RuntimeError(f"missing audio for {len(missing)} reference IDs, e.g. {missing[:3]}")

    groups: dict[str, list[str]] = defaultdict(list)
    for uid, reference in references.items():
        groups[_stratum(_english_word_count(reference))].append(uid)
    for values in groups.values():
        values.sort()
    counts = _allocate_counts(groups, int(cli.count))
    rng = random.Random(int(cli.seed))
    selected: list[str] = []
    for key in sorted(counts):
        candidates = list(groups[key])
        rng.shuffle(candidates)
        selected.extend(sorted(candidates[: counts[key]]))
    selected.sort()

    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for uid in selected:
        reference = references[uid]
        rows.append({
            "utt_id": uid,
            "raw_path": str(audio_by_id[uid]),
            "reference": reference,
            "english_word_count": _english_word_count(reference),
            "stratum": _stratum(_english_word_count(reference)),
        })
    _write_kaldi_manifests(output, rows)
    (output / "manifests" / "selection.json").write_text(
        json.dumps(
            {
                "benchmark_dir": str(benchmark),
                "reference_file": str(text_path),
                "seed": int(cli.seed),
                "requested_count": int(cli.count),
                "selected_count": len(rows),
                "allocation": counts,
                "available_by_stratum": {key: len(value) for key, value in sorted(groups.items())},
                "selected_by_stratum": dict(Counter(row["stratum"] for row in rows)),
                "sampling": "deterministic proportional stratified sampling by English-word count",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    degraded_dir = output / "degraded" / "wav"
    degraded_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "degraded" / "degradation.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if metadata_path.is_file() and not cli.overwrite:
        for line in metadata_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                done[str(item["utt_id"])] = item

    args, degrader, noise_pool, rir_pool = _prepare_degrader(cli.run_config.expanduser().resolve())
    print(
        f"[prepare] selected={len(rows)} seed={cli.seed} stage2={args.degradation_config} "
        f"noise_files={len(noise_pool):,} rir_files={len(rir_pool):,}",
        flush=True,
    )
    with metadata_path.open("w", encoding="utf-8") as metadata_handle:
        for index, row in enumerate(rows, 1):
            uid = row["utt_id"]
            output_wav = degraded_dir / f"{Path(uid).stem}.wav"
            if uid in done and output_wav.is_file() and not cli.overwrite:
                info = done[uid]
            else:
                audio, sample_rate = _load_wave(Path(row["raw_path"]))
                if sample_rate != TARGET_SAMPLE_RATE:
                    raise ValueError(f"{uid} has sample rate {sample_rate}, expected {TARGET_SAMPLE_RATE}")
                clean = torch.from_numpy(_normalise_for_training(audio)).unsqueeze(0)
                degraded, info = degrader.degrade(
                    clean,
                    return_info=True,
                    original_sample_rate=sample_rate,
                    sample_key=uid,
                )
                sf.write(str(output_wav), degraded.squeeze(0).detach().cpu().numpy(), sample_rate, subtype="PCM_16")
                info = {
                    "utt_id": uid,
                    "raw_path": row["raw_path"],
                    "degraded_path": str(output_wav.resolve()),
                    "sample_rate": sample_rate,
                    "duration_seconds": float(audio.shape[0] / sample_rate),
                    **_jsonable(info),
                }
            row["degraded_path"] = str(output_wav.resolve())
            if "degraded_path" not in info:
                info["degraded_path"] = row["degraded_path"]
            metadata_handle.write(json.dumps(info, ensure_ascii=False, sort_keys=True) + "\n")
            if index == 1 or index % 50 == 0 or index == len(rows):
                print(f"[prepare] degraded {index}/{len(rows)}", flush=True)

    _write_kaldi_manifests(output, rows)
    experiment = {
        "name": "codeswitch_asru2019_timuse",
        "selected_count": len(rows),
        "seed": int(cli.seed),
        "sample_rate": TARGET_SAMPLE_RATE,
        "asr_language_prompt": "zho",
        "dream_steps": 2,
        "stage2_run_config": str(cli.run_config.expanduser().resolve()),
        "stage2_degradation_config": str(args.degradation_config),
        "stage2_degradation_seed": int(getattr(args, "degradation_seed", getattr(args, "seed", 42))),
        "noise_pool_files": len(noise_pool),
        "rir_pool_files": len(rir_pool),
        "raw_manifest": str(output / "manifests" / "wav.scp"),
        "degraded_manifest": str(output / "manifests" / "degraded.wav.scp"),
        "degradation_metadata": str(metadata_path),
        "checkpoint": "runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt",
    }
    (output / "experiment.json").write_text(json.dumps(experiment, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[prepare] complete output={output}", flush=True)


if __name__ == "__main__":
    main()
