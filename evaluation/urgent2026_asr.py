"""OWSM transcript generation following URGENT 2026 Track 1 behavior."""

from __future__ import annotations

import json
import hashlib
import os
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


TARGET_SAMPLE_RATE = 16_000
CHUNK_SECONDS = 30
DEFAULT_MODEL_TAG = "espnet/owsm_v3.1_ebf"
DEFAULT_BEAM_SIZE = 5
OFFICIAL_SOURCE_COMMIT = "b1dc3ad1e86419ff0bd666f455bda7936bff0e9a"
CACHE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EvaluationItem:
    utt_id: str
    audio_path: Path
    reference: str
    language_id: str


def _absolutize_existing_model_paths(value: Any, model_root: Path) -> Any:
    """Rewrite paths from an unpacked ESPnet config without changing its source."""

    if isinstance(value, dict):
        return {
            key: _absolutize_existing_model_paths(item, model_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_absolutize_existing_model_paths(item, model_root) for item in value]
    if isinstance(value, tuple):
        return tuple(_absolutize_existing_model_paths(item, model_root) for item in value)
    if isinstance(value, str):
        candidate = Path(value).expanduser()
        if not candidate.is_absolute() and (model_root / candidate).exists():
            return str((model_root / candidate).resolve())
    return value


def _local_model_arguments(model_root: Path) -> dict[str, str]:
    """Prepare Speech2Text arguments for an unpacked Hugging Face model tree."""

    import yaml

    model_root = model_root.expanduser().resolve()
    meta_path = model_root / "meta.yaml"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Local ESPnet model has no meta.yaml: {model_root}")
    with meta_path.open(encoding="utf-8") as handle:
        metadata = yaml.safe_load(handle)
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid ESPnet model metadata: {meta_path}")
    yaml_files = metadata.get("yaml_files")
    model_files = metadata.get("files")
    if not isinstance(yaml_files, dict) or not isinstance(model_files, dict):
        raise ValueError(f"Expected yaml_files/files mappings in {meta_path}")

    cache_key = hashlib.sha256(str(model_root).encode("utf-8")).hexdigest()[:16]
    prepared_root = (
        Path(tempfile.gettempdir())
        / "dream-gsr-metric-cache"
        / "espnet-model-config"
        / cache_key
    )
    prepared_root.mkdir(parents=True, exist_ok=True)
    arguments: dict[str, str] = {}
    for argument, relative_path in yaml_files.items():
        source = model_root / str(relative_path)
        if not source.is_file():
            raise FileNotFoundError(f"Missing ESPnet model config: {source}")
        with source.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        config = _absolutize_existing_model_paths(config, model_root)
        destination = prepared_root / f"{argument}.yaml"
        with destination.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        arguments[str(argument)] = str(destination)
    for argument, relative_path in model_files.items():
        model_file = (model_root / str(relative_path)).resolve()
        if not model_file.is_file():
            raise FileNotFoundError(f"Missing ESPnet model file: {model_file}")
        arguments[str(argument)] = str(model_file)
    return arguments


def _read_keyed_text(path_value: str | Path, *, kind: str) -> dict[str, str]:
    path = Path(path_value).expanduser().resolve()
    values: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                uid, value = line.strip().split(maxsplit=1)
            except ValueError as exc:
                raise ValueError(f"Invalid {kind} line at {path}:{line_number}") from exc
            # Match the official script: later duplicate IDs silently replace
            # earlier values in text and utt2lang dictionaries.
            values[uid] = value
    return values


def load_evaluation_items(
    enhanced_scp: str | Path,
    text_path: str | Path,
    utt2lang_path: str | Path,
) -> list[EvaluationItem]:
    """Parse official-style SCP inputs and preserve enhanced-SCP ordering."""

    references = _read_keyed_text(text_path, kind="transcription")
    languages = _read_keyed_text(utt2lang_path, kind="utt2lang")
    for uid in languages:
        if uid not in references:
            raise KeyError(f"utt2lang ID is missing from transcription file: {uid}")

    scp = Path(enhanced_scp).expanduser().resolve()
    items: list[EvaluationItem] = []
    with scp.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.strip().split()
            if len(fields) != 2:
                raise ValueError(
                    f"Expected '<utt_id> <audio_path>' at {scp}:{line_number}; "
                    "audio paths containing whitespace are not supported"
                )
            uid, audio_text = fields
            if uid not in references:
                raise KeyError(f"Enhanced audio ID is missing from transcription file: {uid}")
            if uid not in languages:
                raise KeyError(f"Enhanced audio ID is missing from utt2lang: {uid}")
            audio_path = Path(audio_text).expanduser()
            if not audio_path.is_absolute():
                # Resolve relative paths exactly once, relative to the process that
                # consumes the SCP, matching Kaldi-style SCP usage.
                audio_path = audio_path.resolve()
            if references[uid] != "<not-available>" and not audio_path.is_file():
                raise FileNotFoundError(f"Enhanced audio does not exist: {audio_path}")
            items.append(EvaluationItem(uid, audio_path, references[uid], languages[uid]))
    if not items:
        raise ValueError(f"Enhanced audio SCP is empty: {scp}")
    return items


def select_job(
    items: list[EvaluationItem], *, num_splits: int = 1, job: int = 1
) -> list[EvaluationItem]:
    """Use the same contiguous split calculation as the official script."""

    size = len(items)
    if not 1 <= job <= num_splits <= size:
        raise ValueError(f"Expected 1 <= job <= num_splits <= {size}")
    interval = size // num_splits
    start = (job - 1) * interval
    end = size if job == num_splits else start + interval
    return items[start:end]


def format_timestamp(
    seconds: float,
    always_include_hours: bool = False,
    decimal_marker: str = ".",
) -> str:
    """Whisper timestamp formatter copied by the official OWSM helper."""

    if seconds < 0:
        raise AssertionError("non-negative timestamp expected")
    milliseconds = round(seconds * 1000.0)
    hours = milliseconds // 3_600_000
    milliseconds -= hours * 3_600_000
    minutes = milliseconds // 60_000
    milliseconds -= minutes * 60_000
    whole_seconds = milliseconds // 1_000
    milliseconds -= whole_seconds * 1_000
    hours_marker = f"{hours:02d}:" if always_include_hours or hours > 0 else ""
    return (
        f"{hours_marker}{minutes:02d}:{whole_seconds:02d}"
        f"{decimal_marker}{milliseconds:03d}"
    )


def owsm_predict(
    model: Any,
    speech: Any,
    sample_rate: int,
    *,
    source_language: str,
    beam_size: int = DEFAULT_BEAM_SIZE,
    long_form: bool = False,
    previous_text: str = "",
) -> str:
    """Decode with the official short/long-form settings and fallback."""

    # librosa imports numba-backed utilities even though this path only uses
    # fix_length. Point numba at a writable location for read-only containers.
    numba_cache = Path(tempfile.gettempdir()) / "dream-gsr-metric-cache" / "numba"
    numba_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(numba_cache))
    import librosa

    if sample_rate != TARGET_SAMPLE_RATE:
        raise AssertionError((sample_rate, TARGET_SAMPLE_RATE))
    model.beam_search.beam_size = int(beam_size)
    language_symbol = f"<{source_language}>"
    task_symbol = "<asr>"

    if long_form:
        try:
            model.maxlenratio = -300
            utterances = model.decode_long(
                speech,
                condition_on_prev_text=False,
                init_text=previous_text,
                end_time_threshold="<29.00>",
                lang_sym=language_symbol,
                task_sym=task_symbol,
            )
            return "\n".join(
                f"[{format_timestamp(start)} --> {format_timestamp(end)}] {result}"
                for start, end, result in utterances
            )
        except Exception as exc:
            # The official helper catches every decoding error and falls back to
            # standard decoding of only the initial 30 seconds.
            warnings.warn(
                "Long-form OWSM decoding failed; falling back to standard "
                f"decoding of the first 30 seconds: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    model.maxlenratio = -min(
        300, int((len(speech) / TARGET_SAMPLE_RATE) * 10)
    )
    speech = librosa.util.fix_length(
        speech, size=TARGET_SAMPLE_RATE * CHUNK_SECONDS
    )
    return model(
        speech,
        previous_text,
        lang_sym=language_symbol,
        task_sym=task_symbol,
    )[0][-2]


class OWSMRecognizer:
    """Load OWSM once and transcribe mono audio with oracle language IDs."""

    def __init__(
        self,
        *,
        model_tag: str = DEFAULT_MODEL_TAG,
        device: str = "cuda",
        beam_size: int = DEFAULT_BEAM_SIZE,
        model: Any | None = None,
    ) -> None:
        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if model is None:
            try:
                from espnet2.bin.s2t_inference import Speech2Text
            except ImportError as exc:
                raise RuntimeError(
                    "OWSM inference requires ESPnet. Run this command in the "
                    "dedicated ESPnet evaluation image."
                ) from exc
            model_path = Path(model_tag).expanduser()
            inference_arguments = {
                "device": device,
                "task_sym": "<asr>",
                "beam_size": beam_size,
                "predict_time": False,
            }
            if model_path.is_dir():
                model_tag = str(model_path.resolve())
                model = Speech2Text(
                    **_local_model_arguments(model_path),
                    **inference_arguments,
                )
            else:
                model = Speech2Text.from_pretrained(
                    model_tag=model_tag,
                    **inference_arguments,
                )
        self.torch = torch
        self.model = model
        self.model_tag = model_tag
        self.device = device
        self.beam_size = beam_size

    def transcribe(self, audio_path: str | Path, language_id: str) -> str:
        import soundfile as sf
        import soxr

        speech, sample_rate = sf.read(str(audio_path), dtype="float32")
        if speech.ndim != 1:
            raise AssertionError(f"URGENT requires mono audio, got {speech.shape}: {audio_path}")
        if sample_rate != TARGET_SAMPLE_RATE:
            speech = soxr.resample(speech, sample_rate, TARGET_SAMPLE_RATE)
            sample_rate = TARGET_SAMPLE_RATE
        long_form = len(speech) > CHUNK_SECONDS * sample_rate
        with self.torch.no_grad():
            return owsm_predict(
                self.model,
                speech,
                sample_rate,
                source_language=language_id,
                beam_size=self.beam_size,
                long_form=long_form,
            )


def _record_matches(
    record: dict[str, Any],
    item: EvaluationItem,
    *,
    model_tag: str,
    beam_size: int,
) -> bool:
    if not item.audio_path.is_file():
        return False
    stat = item.audio_path.stat()
    expected = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "utt_id": item.utt_id,
        "audio_path": str(item.audio_path),
        "audio_size": stat.st_size,
        "audio_mtime_ns": stat.st_mtime_ns,
        "reference": item.reference,
        "language_id": item.language_id,
        "model_tag": model_tag,
        "beam_size": beam_size,
        "official_source_commit": OFFICIAL_SOURCE_COMMIT,
    }
    return all(record.get(key) == value for key, value in expected.items())


def _load_resume_records(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[str(record["utt_id"])] = record
    return records


def generate_transcript_cache(
    items: Iterable[EvaluationItem],
    cache_path: str | Path,
    *,
    recognizer: Any | None = None,
    model_tag: str = DEFAULT_MODEL_TAG,
    device: str = "cuda",
    beam_size: int = DEFAULT_BEAM_SIZE,
    resume: bool = False,
) -> list[dict[str, Any]]:
    """Run OWSM and stream reusable transcript records to JSONL."""

    cache = Path(cache_path).expanduser().resolve()
    cache.parent.mkdir(parents=True, exist_ok=True)
    previous = _load_resume_records(cache) if resume else {}
    active_recognizer = recognizer
    effective_model_tag = recognizer.model_tag if recognizer is not None else model_tag
    effective_beam_size = recognizer.beam_size if recognizer is not None else beam_size
    output: list[dict[str, Any]] = []
    with cache.open("w", encoding="utf-8") as handle:
        for item in items:
            if item.reference == "<not-available>":
                print(f"{item.utt_id} skipped because reference text is not available")
                continue
            cached = previous.get(item.utt_id)
            if cached is not None and _record_matches(
                cached,
                item,
                model_tag=effective_model_tag,
                beam_size=effective_beam_size,
            ):
                record = cached
                print(f"{item.utt_id} reused from transcript cache", flush=True)
            else:
                if active_recognizer is None:
                    active_recognizer = OWSMRecognizer(
                        model_tag=model_tag,
                        device=device,
                        beam_size=beam_size,
                    )
                hypothesis = active_recognizer.transcribe(
                    item.audio_path, item.language_id
                )
                stat = item.audio_path.stat()
                record = {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "utt_id": item.utt_id,
                    "audio_path": str(item.audio_path),
                    "audio_size": stat.st_size,
                    "audio_mtime_ns": stat.st_mtime_ns,
                    "reference": item.reference,
                    "language_id": item.language_id,
                    "hypothesis": hypothesis,
                    "model_tag": active_recognizer.model_tag,
                    "beam_size": active_recognizer.beam_size,
                    "sample_rate": TARGET_SAMPLE_RATE,
                    "official_source_commit": OFFICIAL_SOURCE_COMMIT,
                }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            output.append(record)
    if not output:
        raise ValueError("No utterances with available references were transcribed")
    return output
