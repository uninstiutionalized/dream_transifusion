"""Delta CAcc for AATC: use clean-speech ASR as pseudo-reference.

Pipeline:
  1. OWSM Speech2Language LID on clean speech → per-utterance language ID
  2. OWSM ASR on clean speech (with detected language) → pseudo-reference
  3. OWSM ASR on enhanced/noisy speech (same language) → hypothesis
  4. Score hypothesis against pseudo-reference → delta CAcc

Usage:
  python -m evaluation.aatc_delta_cacc \
    --clean-dir /path/to/clean \
    --enhanced-dir /path/to/enhanced/wav \
    --output-dir /path/to/eval/delta_cacc \
    --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation._espnet_model import load_local_espnet_model_arguments
from enhance_dream.device import resolve_device
from evaluation.urgent2026_asr import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_MODEL_TAG,
    OWSMRecognizer,
    TARGET_SAMPLE_RATE,
    CACHE_SCHEMA_VERSION,
    OFFICIAL_SOURCE_COMMIT,
    select_job,
)
from evaluation.urgent2026_score import (
    score_transcripts,
    write_scoring_outputs,
)

_LOCAL_MODEL = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf")
DEFAULT_DELTA_MODEL_TAG = (
    str(_LOCAL_MODEL) if _LOCAL_MODEL.is_dir() else DEFAULT_MODEL_TAG
)


# ---------------------------------------------------------------------------
# Phase 1: Language Identification
# ---------------------------------------------------------------------------

def detect_languages(
    wav_paths: list[Path],
    *,
    model_tag: str = DEFAULT_MODEL_TAG,
    device: str = "auto",
) -> dict[str, str]:
    """Run OWSM Speech2Language on each wav and return {stem: lang_id}."""

    import soundfile as sf
    import soxr
    import torch
    device = str(resolve_device(device))
    from espnet2.bin.s2t_inference_language import Speech2Language

    model_path = Path(model_tag).expanduser()
    if model_path.is_dir():
        model_path = model_path.resolve()
        s2l = Speech2Language(
            **load_local_espnet_model_arguments(model_path),
            device=device,
            nbest=1,
        )
    else:
        s2l = Speech2Language.from_pretrained(
            model_tag=model_tag,
            device=device,
            nbest=1,
        )

    utt2lang: dict[str, str] = {}
    for wav in wav_paths:
        speech, sr = sf.read(str(wav), dtype="float32")
        if speech.ndim != 1:
            raise ValueError(f"Expected mono audio, got shape {speech.shape}: {wav}")
        if sr != TARGET_SAMPLE_RATE:
            speech = soxr.resample(speech, sr, TARGET_SAMPLE_RATE)
        with torch.no_grad():
            results = s2l(speech)
        # results is list of (lang_token, prob); lang_token like "<eng>"
        lang_token = results[0][0]  # top-1
        lang_id = lang_token.strip("<>")
        utt_id = wav.stem
        utt2lang[utt_id] = lang_id
        print(f"  LID {utt_id}: {lang_id} (p={results[0][1]:.3f})", flush=True)

    return utt2lang


# ---------------------------------------------------------------------------
# Phase 2: ASR (clean or enhanced)
# ---------------------------------------------------------------------------

def run_asr(
    wav_paths: list[Path],
    utt2lang: dict[str, str],
    references: dict[str, str],
    cache_path: Path,
    *,
    recognizer: OWSMRecognizer,
    resume: bool = False,
) -> list[dict[str, Any]]:
    """Run OWSM ASR and write a transcript cache JSONL.

    *references* maps utt_id → reference text.  For the clean pass use a
    dummy like ``"_"`` (must NOT be ``"<not-available>"`` which skips ASR).
    """

    previous: dict[str, dict[str, Any]] = {}
    if resume and cache_path.is_file():
        with cache_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    previous[str(rec["utt_id"])] = rec

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    output: list[dict[str, Any]] = []
    with cache_path.open("w", encoding="utf-8") as fh:
        for wav in wav_paths:
            utt_id = wav.stem
            lang = utt2lang[utt_id]
            ref = references.get(utt_id, "_")

            cached = previous.get(utt_id)
            if cached is not None and _cache_hit(cached, wav, ref, lang, recognizer):
                record = cached
                print(f"  ASR {utt_id}: reused", flush=True)
            else:
                hyp = recognizer.transcribe(wav, lang)
                stat = wav.stat()
                record = {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "utt_id": utt_id,
                    "audio_path": str(wav),
                    "audio_size": stat.st_size,
                    "audio_mtime_ns": stat.st_mtime_ns,
                    "reference": ref,
                    "language_id": lang,
                    "hypothesis": hyp,
                    "model_tag": recognizer.model_tag,
                    "beam_size": recognizer.beam_size,
                    "sample_rate": TARGET_SAMPLE_RATE,
                    "official_source_commit": OFFICIAL_SOURCE_COMMIT,
                }
                print(f"  ASR {utt_id}: {hyp[:80]}", flush=True)

            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            output.append(record)

    return output


def _cache_hit(
    record: dict[str, Any],
    wav: Path,
    reference: str,
    language_id: str,
    recognizer: OWSMRecognizer,
) -> bool:
    if not wav.is_file():
        return False
    stat = wav.stat()
    expected = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "audio_size": stat.st_size,
        "audio_mtime_ns": stat.st_mtime_ns,
        "reference": reference,
        "language_id": language_id,
        "model_tag": recognizer.model_tag,
        "beam_size": recognizer.beam_size,
    }
    return all(record.get(k) == v for k, v in expected.items()) and "hypothesis" in record


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _audio_by_stem(directory: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for pattern in ("*.wav", "*.flac"):
        for path in sorted(directory.glob(pattern)):
            files.setdefault(path.stem, path)
    return files


def _discover_pairs(
    clean_dir: Path, enhanced_dir: Path
) -> tuple[list[str], dict[str, Path], dict[str, Path]]:
    clean_wavs = _audio_by_stem(clean_dir)
    enhanced_wavs = _audio_by_stem(enhanced_dir)
    common = sorted(clean_wavs.keys() & enhanced_wavs.keys())
    if not common:
        raise ValueError(
            f"No matching WAV/FLAC filenames between {clean_dir} and {enhanced_dir}"
        )
    print(
        f"Found {len(common)} paired utterances "
        f"(clean={len(clean_wavs)}, enhanced={len(enhanced_wavs)})",
        flush=True,
    )
    return common, clean_wavs, enhanced_wavs


def _load_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                uid = str(rec["utt_id"])
                if uid in seen:
                    raise ValueError(f"Duplicate utterance across caches: {uid}")
                seen.add(uid)
                records.append(rec)
    return records


def _shard_cache_path(output_dir: Path, stem: str, *, num_splits: int, job: int) -> Path:
    if num_splits == 1:
        return output_dir / f"{stem}.jsonl"
    return output_dir / f"{stem}.{job}.jsonl"


def _write_summary(
    enhanced_records: list[dict[str, Any]],
    output_dir: Path,
    *,
    clean_dir: Path,
    enhanced_dir: Path,
) -> dict[str, Any]:
    print("[Phase 3] Scoring delta CAcc...", flush=True)
    scored, summary = score_transcripts(enhanced_records)
    write_scoring_outputs(scored, summary, output_dir)
    summary["description"] = (
        "Delta CAcc: enhanced ASR scored against clean-speech ASR (pseudo-reference). "
        f"clean_dir={clean_dir}, enhanced_dir={enhanced_dir}"
    )
    with (output_dir / "delta_cacc_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(
        f"\nDelta CAcc={summary['CAcc']:.4f}  "
        f"CER={summary['CER']:.4f}  WER={summary['WER']:.4f}  "
        f"({summary['num_utterances']} utterances)",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> dict[str, Any] | None:
    parser = argparse.ArgumentParser(
        description="AATC delta CAcc: clean ASR as pseudo-reference"
    )
    parser.add_argument("--clean-dir", required=True, help="Directory of clean WAVs")
    parser.add_argument("--enhanced-dir", required=True, help="Directory of enhanced/noisy WAVs")
    parser.add_argument("--output-dir", required=True, help="Output directory for results")
    parser.add_argument("--device", default="auto", choices=("cuda", "cpu", "auto", "npu", "npu:0"))
    parser.add_argument("--model-tag", default=DEFAULT_DELTA_MODEL_TAG)
    parser.add_argument("--beam-size", type=int, default=DEFAULT_BEAM_SIZE)
    parser.add_argument("--resume", action="store_true", help="Reuse existing caches")
    parser.add_argument(
        "--phase",
        choices=("all", "lid", "asr-clean", "asr-enhanced", "score"),
        default="all",
        help="Run one pipeline stage (for multi-GPU ASR) or the full job",
    )
    parser.add_argument("--num-splits", type=int, default=1)
    parser.add_argument("--job", type=int, default=1)
    args = parser.parse_args(argv)

    clean_dir = Path(args.clean_dir).expanduser().resolve()
    enhanced_dir = Path(args.enhanced_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    common, clean_wavs, enhanced_wavs = _discover_pairs(clean_dir, enhanced_dir)
    clean_list = [clean_wavs[uid] for uid in common]
    enhanced_list = [enhanced_wavs[uid] for uid in common]
    lid_cache = output_dir / "utt2lang.json"

    if args.phase in ("all", "lid"):
        if args.resume and lid_cache.is_file():
            print("[Phase 1] Loading cached LID results", flush=True)
            with lid_cache.open() as fh:
                utt2lang = json.load(fh)
            missing = set(common) - set(utt2lang)
            if missing:
                print(f"  {len(missing)} new utterances need LID, running...", flush=True)
                extra = detect_languages(
                    [clean_wavs[uid] for uid in sorted(missing)],
                    model_tag=args.model_tag,
                    device=args.device,
                )
                utt2lang.update(extra)
                with lid_cache.open("w") as fh:
                    json.dump(utt2lang, fh, indent=2)
        else:
            print("[Phase 1] Running OWSM LID on clean speech...", flush=True)
            utt2lang = detect_languages(
                clean_list, model_tag=args.model_tag, device=args.device
            )
            with lid_cache.open("w") as fh:
                json.dump(utt2lang, fh, indent=2)
        from collections import Counter
        lang_counts = Counter(utt2lang[uid] for uid in common)
        print(f"  Language distribution: {dict(lang_counts)}", flush=True)
        if args.phase == "lid":
            return None
    else:
        if not lid_cache.is_file():
            raise FileNotFoundError(f"Need {lid_cache} before --phase {args.phase}")
        with lid_cache.open() as fh:
            utt2lang = json.load(fh)
        missing = set(common) - set(utt2lang)
        if missing:
            raise KeyError(f"utt2lang.json is missing {len(missing)} IDs, e.g. {sorted(missing)[:5]}")

    if args.phase == "score":
        enhanced_paths = sorted(output_dir.glob("transcripts.enhanced*.jsonl"))
        if not enhanced_paths:
            raise FileNotFoundError(f"No transcripts.enhanced*.jsonl in {output_dir}")
        return _write_summary(
            _load_jsonl(enhanced_paths),
            output_dir,
            clean_dir=clean_dir,
            enhanced_dir=enhanced_dir,
        )

    if args.phase in ("all", "asr-clean"):
        print("[Phase 2a] Running OWSM ASR on clean speech...", flush=True)
        job_clean = select_job(clean_list, num_splits=args.num_splits, job=args.job)
        recognizer = OWSMRecognizer(
            model_tag=args.model_tag, device=args.device, beam_size=args.beam_size
        )
        dummy_refs = {uid: "_" for uid in common}
        run_asr(
            job_clean,
            utt2lang,
            dummy_refs,
            _shard_cache_path(
                output_dir, "transcripts.clean",
                num_splits=args.num_splits, job=args.job,
            ),
            recognizer=recognizer,
            resume=args.resume,
        )
        if args.phase == "asr-clean":
            return None

    clean_paths = (
        [output_dir / "transcripts.clean.jsonl"]
        if args.phase == "all" and args.num_splits == 1
        else sorted(output_dir.glob("transcripts.clean*.jsonl"))
    )
    clean_records = _load_jsonl(clean_paths)
    clean_hyps = {str(r["utt_id"]): r["hypothesis"] for r in clean_records}
    missing_refs = set(common) - set(clean_hyps)
    if missing_refs:
        raise KeyError(
            f"Clean ASR cache is missing {len(missing_refs)} IDs, "
            f"e.g. {sorted(missing_refs)[:5]}"
        )

    if args.phase in ("all", "asr-enhanced"):
        print("[Phase 2b] Running OWSM ASR on enhanced speech...", flush=True)
        if args.phase == "asr-enhanced":
            recognizer = OWSMRecognizer(
                model_tag=args.model_tag, device=args.device, beam_size=args.beam_size
            )
        job_enh = select_job(enhanced_list, num_splits=args.num_splits, job=args.job)
        enhanced_records = run_asr(
            job_enh,
            utt2lang,
            clean_hyps,
            _shard_cache_path(
                output_dir, "transcripts.enhanced",
                num_splits=args.num_splits, job=args.job,
            ),
            recognizer=recognizer,
            resume=args.resume,
        )
        if args.phase == "asr-enhanced":
            return None
        if args.num_splits > 1:
            enhanced_records = _load_jsonl(
                sorted(output_dir.glob("transcripts.enhanced*.jsonl"))
            )
        return _write_summary(
            enhanced_records,
            output_dir,
            clean_dir=clean_dir,
            enhanced_dir=enhanced_dir,
        )

    return None


if __name__ == "__main__":
    main()
