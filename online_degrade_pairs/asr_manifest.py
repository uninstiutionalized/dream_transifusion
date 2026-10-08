"""Build normalized, dual-style ASR manifests from local speech corpora.

The runtime training pipeline should not need to know how each upstream corpus
stores its transcripts.  This module converts those corpus-specific layouts to
one JSONL schema with a mandatory plain transcript and an optional naturally
written transcript.
"""

from __future__ import annotations

import csv
import itertools
import json
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Sequence


NORMALIZER_VERSION = "asr_dual_style_v1"
AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a")
_MARKUP_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_PINYIN_RE = re.compile(r"^[a-züv:]+[0-5]$", re.IGNORECASE)
_GIGASPEECH_PUNCTUATION = {
    "<COMMA>": ",",
    "<PERIOD>": ".",
    "<QUESTIONMARK>": "?",
    "<EXCLAMATIONPOINT>": "!",
}


@dataclass(frozen=True)
class TranscriptCandidate:
    path: Path
    raw_text: str
    language: str
    source: str
    split: str
    utterance_id: str
    root: Path
    written_available: bool


@dataclass(frozen=True)
class ASRManifestEntry:
    path: str
    relative_path: str
    duration: float
    text_plain: str
    text_written: str | None
    raw_text: str
    available_styles: list[str]
    language: str
    source: str
    split: str
    utterance_id: str
    normalizer: str = NORMALIZER_VERSION


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_written_text(text: str) -> str:
    """Apply only lossless-ish cleanup; preserve casing and punctuation."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_plain_text(text: str, language: str) -> str:
    """Create a lowercase lexical transcript without punctuation."""
    text = normalize_written_text(text).lower()
    pieces: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if char == "'":
            pieces.append(char)
        elif category.startswith("P") or category.startswith("S"):
            pieces.append(" ")
        else:
            pieces.append(char)
    plain = _WHITESPACE_RE.sub(" ", "".join(pieces)).strip()
    if language.lower().split("-", 1)[0] == "zh":
        plain = plain.replace(" ", "")
    return plain


def _read_id_filter(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    ids: set[str] = set()
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            value = line.strip().split(maxsplit=1)[0] if line.strip() else ""
            if value and not value.startswith("#"):
                ids.add(Path(value).stem)
    return ids


def _audio_index(root: Path, *, suffix: str | None = None) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        stem = path.stem
        if suffix is not None:
            if not stem.endswith(suffix):
                continue
            stem = stem[: -len(suffix)]
        index.setdefault(stem, path)
    return index


def iter_mls(
    root: Path,
    splits: Sequence[str],
    language: str,
    source: str,
    _: Path | None = None,
) -> Iterator[TranscriptCandidate]:
    for split in splits:
        split_root = root / split
        transcript_path = split_root / "transcripts.txt"
        with transcript_path.open("r", encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    raise ValueError(f"Bad MLS transcript line {line_no}: {transcript_path}")
                utterance_id, text = parts
                id_parts = utterance_id.split("_")
                if len(id_parts) < 2:
                    raise ValueError(f"Unexpected MLS utterance id {utterance_id!r}")
                audio_path = split_root / "audio" / id_parts[0] / id_parts[1] / f"{utterance_id}.flac"
                yield TranscriptCandidate(
                    audio_path, text, language, source, split, utterance_id, root, False
                )


def iter_libritts_r(
    root: Path,
    splits: Sequence[str],
    language: str,
    source: str,
    split_file: Path | None = None,
) -> Iterator[TranscriptCandidate]:
    if split_file is not None and split_file.suffix == ".json":
        # Fast path: use pre-built filelist manifest instead of rglob
        payload = json.load(split_file.open("r", encoding="utf-8"))
        manifest_root = Path(str(payload["root"]))
        audio_paths: Iterable[Path] = (manifest_root / rel for rel in payload["files"])
    else:
        audio_paths = itertools.chain.from_iterable(
            sorted((root / split).rglob("*.wav")) for split in splits
        )
    for audio_path in audio_paths:
        # Determine split from path
        try:
            rel = audio_path.relative_to(root)
            split = rel.parts[0]
        except (ValueError, IndexError):
            split = splits[0] if splits else "train"
        original = audio_path.with_suffix(".original.txt")
        normalized = audio_path.with_suffix(".normalized.txt")
        transcript_path = original if original.is_file() else normalized
        if not transcript_path.is_file():
            yield TranscriptCandidate(audio_path, "", language, source, split, audio_path.stem, root, True)
            continue
        text = transcript_path.read_text(encoding="utf-8-sig").strip()
        yield TranscriptCandidate(audio_path, text, language, source, split, audio_path.stem, root, True)


def iter_vctk(
    root: Path,
    splits: Sequence[str],
    language: str,
    source: str,
    split_file: Path | None = None,
) -> Iterator[TranscriptCandidate]:
    allowed = _read_id_filter(split_file)
    split = splits[0]
    audio_root = root / "wav48_silence_trimmed"
    for text_path in sorted((root / "txt").glob("*/*.txt")):
        utterance_id = text_path.stem
        if allowed is not None and utterance_id not in allowed:
            continue
        speaker = text_path.parent.name
        audio_path = audio_root / speaker / f"{utterance_id}_mic1.flac"
        text = text_path.read_text(encoding="utf-8-sig").strip()
        yield TranscriptCandidate(audio_path, text, language, source, split, utterance_id, root, True)


def iter_esd(
    root: Path,
    splits: Sequence[str],
    language: str,
    source: str,
    split_file: Path | None = None,
) -> Iterator[TranscriptCandidate]:
    allowed = _read_id_filter(split_file)
    split = splits[0]
    for speaker_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        transcript_path = speaker_dir / f"{speaker_dir.name}.txt"
        if not transcript_path.is_file():
            continue
        with transcript_path.open("r", encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, start=1):
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                utterance_id, text, emotion = parts[0], "\t".join(parts[1:-1]), parts[-1]
                if allowed is not None and utterance_id not in allowed:
                    continue
                audio_path = speaker_dir / emotion / f"{utterance_id}.wav"
                sample_language = language
                if language == "auto":
                    sample_language = "zh" if speaker_dir.name.isdigit() and int(speaker_dir.name) <= 10 else "en"
                yield TranscriptCandidate(
                    audio_path, text, sample_language, source, split, utterance_id, root, True
                )


def _aishell_text(payload: str) -> str:
    tokens = payload.split()
    lexical: list[str] = []
    for token in tokens:
        if _PINYIN_RE.fullmatch(token):
            continue
        # Some AISHELL-3 lines attach sentence punctuation to the final pinyin
        # syllable (for example ``hao3！``). Drop the syllable but retain that
        # punctuation for the written-style transcript.
        pinyin_with_tail = re.fullmatch(r"([a-züv:]+[0-5])(.+)", token, re.IGNORECASE)
        if pinyin_with_tail and all(unicodedata.category(char).startswith("P") for char in pinyin_with_tail.group(2)):
            lexical.append(pinyin_with_tail.group(2))
            continue
        lexical.append(token)
    return "".join(lexical)


def iter_aishell3(
    root: Path,
    splits: Sequence[str],
    language: str,
    source: str,
    split_file: Path | None = None,
) -> Iterator[TranscriptCandidate]:
    allowed = _read_id_filter(split_file)
    split = splits[0]
    audio_by_id = _audio_index(root / "wav")
    transcript_path = root / "content.txt"
    with transcript_path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Bad AISHELL-3 line {line_no}: {transcript_path}")
            filename, payload = parts
            utterance_id = Path(filename).stem
            if allowed is not None and utterance_id not in allowed:
                continue
            audio_path = audio_by_id.get(utterance_id, root / "wav" / filename)
            yield TranscriptCandidate(
                audio_path, _aishell_text(payload), language, source, split, utterance_id, root, False
            )


def iter_expresso(
    root: Path,
    splits: Sequence[str],
    language: str,
    source: str,
    split_file: Path | None = None,
) -> Iterator[TranscriptCandidate]:
    split = splits[0]
    if split_file is None:
        candidates = [
            root / "splits" / f"{split}.txt",
            root / "splits" / f"read_{split}.txt",
            root / "splits" / split,
        ]
        split_file = next((path for path in candidates if path.is_file()), None)
    allowed = _read_id_filter(split_file)
    audio_by_id = _audio_index(root / "audio_48khz" / "read")
    transcript_path = root / "read_transcriptions.txt"
    with transcript_path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Bad Expresso line {line_no}: {transcript_path}")
            utterance_id, text = parts
            if allowed is not None and utterance_id not in allowed:
                continue
            text = _MARKUP_RE.sub(" ", text).replace("*", "")
            audio_path = audio_by_id.get(utterance_id, root / "audio_48khz" / "read" / f"{utterance_id}.wav")
            yield TranscriptCandidate(audio_path, text, language, source, split, utterance_id, root, True)


def _gigaspeech_clean_text(text: str) -> str:
    # Convert special punctuation tokens to actual punctuation characters
    for token, punctuation in _GIGASPEECH_PUNCTUATION.items():
        text = text.replace(token, punctuation)
    # Remove non-lexical event tags (<SIL>, <NOISE>, <MUSIC>, etc.)
    text = _MARKUP_RE.sub(" ", text)
    text = re.sub(r"\s+([,.?!])", r"\1", text)
    text = re.sub(r"([,.?!])(?=[^\s,.?!])", r"\1 ", text)
    return normalize_written_text(text)


def iter_gigaspeech(
    root: Path,
    splits: Sequence[str],
    language: str,
    source: str,
    _: Path | None = None,
) -> Iterator[TranscriptCandidate]:
    for split in splits:
        metadata_root = root / "metadata" / f"{split}_metadata"
        metadata_files = sorted(metadata_root.glob("*_metadata.csv"))
        if not metadata_files:
            raise FileNotFoundError(f"No GigaSpeech metadata CSV files under {metadata_root}")
        audio_split_root = root / "audio" / f"{split}_files"
        for metadata_path in metadata_files:
            chunk_name = metadata_path.stem
            if chunk_name.endswith("_metadata"):
                chunk_name = chunk_name[: -len("_metadata")]
            chunk_audio_root = audio_split_root / chunk_name
            with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                required = {"sid", "text_tn"}
                missing = required.difference(reader.fieldnames or [])
                if missing:
                    raise ValueError(
                        f"GigaSpeech metadata {metadata_path} missing columns {sorted(missing)}"
                    )
                for row in reader:
                    utterance_id = str(row.get("sid") or "").strip()
                    if not utterance_id:
                        continue
                    text = _gigaspeech_clean_text(str(row.get("text_tn") or ""))
                    # Prefer pre-segmented wav in the chunk directory; fall back
                    # to an explicit path column only when the chunk wav is absent.
                    chunk_wav = chunk_audio_root / f"{utterance_id}.wav"
                    if chunk_wav.is_file():
                        audio_path = chunk_wav
                    else:
                        supplied_path = str(
                            row.get("audio_path") or row.get("wav_path") or row.get("path") or ""
                        ).strip()
                        if supplied_path:
                            audio_path = Path(supplied_path).expanduser()
                            if not audio_path.is_absolute():
                                audio_path = root / audio_path
                        else:
                            audio_path = chunk_wav
                    yield TranscriptCandidate(
                        audio_path,
                        text,
                        language,
                        source,
                        split,
                        utterance_id,
                        root,
                        False,  # all-caps text lacks casing info; not natural written form
                    )


def iter_common_voice(
    root: Path,
    splits: Sequence[str],
    language: str,
    source: str,
    _: Path | None = None,
) -> Iterator[TranscriptCandidate]:
    language_dir = language.lower().split("-", 1)[0]
    for split in splits:
        transcript_path = root / "transcript" / language_dir / f"{split}.tsv"
        if not transcript_path.is_file():
            raise FileNotFoundError(f"Common Voice transcript not found: {transcript_path}")
        with transcript_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            required = {"path", "sentence"}
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"Common Voice transcript {transcript_path} missing columns {sorted(missing)}"
                )
            for row in reader:
                relative_audio = str(row.get("path") or "").strip()
                if not relative_audio:
                    continue
                supplied_path = Path(relative_audio).expanduser()
                if supplied_path.is_absolute():
                    audio_path = supplied_path
                else:
                    # The local inventory uses split-specific audio folders.
                    # Keep fallbacks for an unmodified official Common Voice
                    # release, whose TSV paths usually point into ``clips``.
                    candidates = [
                        root / "audio" / language_dir / split / supplied_path,
                        root / "audio" / language_dir / supplied_path,
                        root / language_dir / "clips" / supplied_path,
                        root / "clips" / supplied_path,
                    ]
                    audio_path = next((path for path in candidates if path.is_file()), candidates[0])
                utterance_id = supplied_path.stem
                yield TranscriptCandidate(
                    audio_path,
                    str(row.get("sentence") or ""),
                    language,
                    source,
                    split,
                    utterance_id,
                    root,
                    True,
                )


DATASET_READERS = {
    "mls": iter_mls,
    "libritts_r": iter_libritts_r,
    "vctk": iter_vctk,
    "esd": iter_esd,
    "aishell3": iter_aishell3,
    "expresso": iter_expresso,
    "gigaspeech": iter_gigaspeech,
    "common_voice": iter_common_voice,
}


DEFAULT_SPLITS = {
    "mls": ["train"],
    "libritts_r": ["train-clean-100", "train-clean-360", "train-other-500"],
    "vctk": ["all"],
    "esd": ["all"],
    "aishell3": ["train"],
    "expresso": ["train"],
    "gigaspeech": ["xs"],
    "common_voice": ["train"],
}


def iter_transcripts(
    dataset: str,
    root: Path,
    *,
    splits: Sequence[str] | None,
    language: str,
    source: str,
    split_file: Path | None = None,
) -> Iterable[TranscriptCandidate]:
    dataset = dataset.lower()
    if dataset not in DATASET_READERS:
        raise ValueError(f"Unsupported ASR dataset {dataset!r}; choose from {sorted(DATASET_READERS)}")
    selected_splits = list(splits or DEFAULT_SPLITS[dataset])
    return DATASET_READERS[dataset](root, selected_splits, language, source, split_file)


def _probe_duration(candidate: TranscriptCandidate) -> tuple[TranscriptCandidate, float | None, str | None]:
    if not candidate.path.is_file():
        return candidate, None, "missing_audio"
    try:
        import soundfile as sf

        info = sf.info(str(candidate.path))
        if int(info.samplerate) <= 0 or int(info.frames) <= 0:
            return candidate, None, "empty_audio"
        return candidate, float(info.frames) / float(info.samplerate), None
    except Exception as soundfile_exc:  # noqa: BLE001 - MP3 support varies by libsndfile build
        try:
            import torchaudio

            info = torchaudio.info(str(candidate.path))
            if int(info.sample_rate) <= 0 or int(info.num_frames) <= 0:
                return candidate, None, "empty_audio"
            return candidate, float(info.num_frames) / float(info.sample_rate), None
        except Exception as torchaudio_exc:  # noqa: BLE001 - report and continue corpus audit
            return candidate, None, (
                f"decode_error:{type(soundfile_exc).__name__}+{type(torchaudio_exc).__name__}"
            )


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _entry_from_candidate(candidate: TranscriptCandidate, duration: float) -> ASRManifestEntry | None:
    written = normalize_written_text(candidate.raw_text)
    plain = normalize_plain_text(written, candidate.language)
    if not plain:
        return None
    text_written = written if candidate.written_available and written else None
    styles = ["plain"] + (["written"] if text_written is not None else [])
    return ASRManifestEntry(
        path=str(candidate.path.resolve()),
        relative_path=_relative_path(candidate.path, candidate.root),
        duration=round(float(duration), 6),
        text_plain=plain,
        text_written=text_written,
        raw_text=candidate.raw_text,
        available_styles=styles,
        language=candidate.language,
        source=candidate.source,
        split=candidate.split,
        utterance_id=candidate.utterance_id,
    )


def _load_audio_manifest(manifest_path: Path) -> dict[str, Path]:
    """Load an existing filelist manifest and return a stem→absolute_path index."""
    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    root = Path(str(payload["root"]))
    index: dict[str, Path] = {}
    for rel in payload["files"]:
        path = root / rel
        stem = Path(rel).stem
        # Strip _mic1 suffix for VCTK compatibility
        clean_stem = stem[: -len("_mic1")] if stem.endswith("_mic1") else stem
        index.setdefault(clean_stem, path)
        if clean_stem != stem:
            index.setdefault(stem, path)
    return index


def _load_duration_index(duration_index_path: Path) -> dict[str, float]:
    """Load a pre-scanned duration index JSON and return a stem→seconds mapping.

    The raw index uses relative paths as keys (e.g. ``p225/p225_001_mic1.flac``).
    We build an additional stem-based lookup for fast matching.
    """
    with duration_index_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw = payload.get("durations") or {}
    index: dict[str, float] = {}
    for rel_path, dur in raw.items():
        index[rel_path] = dur
        stem = Path(rel_path).stem
        index.setdefault(stem, dur)
        # Also strip _mic1/_mic2 suffix for VCTK
        if stem.endswith("_mic1") or stem.endswith("_mic2"):
            index.setdefault(stem[:-5], dur)
    return index


def _probe_with_index(
    candidate: TranscriptCandidate,
    audio_index: dict[str, Path],
    duration_map: dict[str, float] | None,
) -> tuple[TranscriptCandidate, float | None, str | None]:
    """Resolve audio path and duration from pre-built indices without touching disk."""
    stem = candidate.path.stem
    # Strip _mic1 for VCTK
    clean_stem = stem[: -len("_mic1")] if stem.endswith("_mic1") else stem
    resolved_path = audio_index.get(clean_stem) or audio_index.get(stem)
    if resolved_path is None:
        return candidate, None, "missing_audio"
    # Replace the candidate path with the one from the manifest
    patched = TranscriptCandidate(
        resolved_path,
        candidate.raw_text,
        candidate.language,
        candidate.source,
        candidate.split,
        candidate.utterance_id,
        candidate.root,
        candidate.written_available,
    )
    # Look up duration from pre-scanned index
    if duration_map is not None:
        # Keys in duration_map may be relative paths or utterance ids
        rel_key = _relative_path(resolved_path, candidate.root)
        dur = duration_map.get(rel_key) or duration_map.get(clean_stem) or duration_map.get(stem)
        if dur is not None:
            return patched, float(dur), None
    # Fallback: probe from disk
    return _probe_duration(patched)


def build_asr_manifest(
    *,
    dataset: str,
    root: Path,
    out_path: Path,
    language: str,
    source: str | None = None,
    splits: Sequence[str] | None = None,
    split_file: Path | None = None,
    max_seconds: float = 10.0,
    min_seconds: float = 0.1,
    workers: int = 1,
    audio_manifest: Path | None = None,
    duration_index: Path | None = None,
) -> dict[str, object]:
    """Build one atomic JSONL manifest and a sibling ``.stats.json`` report.

    When *audio_manifest* is provided (a ``configs/manifests/*.json`` file),
    audio paths are resolved from that pre-built index instead of probing the
    filesystem.  When *duration_index* is also provided (a
    ``configs/duration_index/*.durations.json`` file), durations are looked up
    without reading audio headers at all.
    """
    root = root.expanduser().resolve()
    source = source or dataset
    candidates = iter_transcripts(
        dataset,
        root,
        splits=splits,
        language=language,
        source=source,
        split_file=None if split_file is None else split_file.expanduser().resolve(),
    )
    out_path = out_path.expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    counts: Counter[str] = Counter()
    hours = 0.0

    # Pre-built indices mode: no filesystem scan, no audio header reads
    audio_idx: dict[str, Path] | None = None
    duration_map: dict[str, float] | None = None
    if audio_manifest is not None:
        audio_idx = _load_audio_manifest(audio_manifest.expanduser())
    if duration_index is not None:
        duration_map = _load_duration_index(duration_index.expanduser())

    if audio_idx is not None:
        # Fast path: resolve everything from indices
        def _resolve(c: TranscriptCandidate) -> tuple[TranscriptCandidate, float | None, str | None]:
            return _probe_with_index(c, audio_idx, duration_map)  # type: ignore[arg-type]

        if int(workers) > 1:
            pool = ThreadPoolExecutor(max_workers=int(workers))
            results = pool.map(_resolve, candidates, chunksize=256)
        else:
            pool = None
            results = map(_resolve, candidates)
    else:
        # Original path: probe audio from disk
        if int(workers) > 1:
            pool = ThreadPoolExecutor(max_workers=int(workers))
            results = pool.map(_probe_duration, candidates, chunksize=128)
        else:
            pool = None
            results = map(_probe_duration, candidates)

    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            for candidate, duration, error in results:
                counts["total"] += 1
                if error is not None or duration is None:
                    counts[error or "duration_error"] += 1
                    continue
                if duration < float(min_seconds):
                    counts["too_short"] += 1
                    continue
                if duration > float(max_seconds):
                    counts["too_long"] += 1
                    continue
                entry = _entry_from_candidate(candidate, duration)
                if entry is None:
                    counts["empty_text"] += 1
                    continue
                handle.write(json.dumps(asdict(entry), ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
                counts["kept"] += 1
                counts[f"style_{'+'.join(entry.available_styles)}"] += 1
                counts[f"language_{entry.language}"] += 1
                hours += duration / 3600.0
        tmp_path.replace(out_path)
    finally:
        if pool is not None:
            pool.shutdown()

    stats: dict[str, object] = {
        "status": "ok",
        "created_at": utc_now_iso(),
        "dataset": dataset,
        "source": source,
        "root": str(root),
        "output": str(out_path.resolve()),
        "normalizer": NORMALIZER_VERSION,
        "language": language,
        "splits": list(splits or DEFAULT_SPLITS[dataset]),
        "split_file": None if split_file is None else str(split_file),
        "min_seconds": float(min_seconds),
        "max_seconds": float(max_seconds),
        "duration_hours_kept": round(hours, 6),
        "counts": dict(sorted(counts.items())),
        "audio_manifest": None if audio_manifest is None else str(audio_manifest),
        "duration_index": None if duration_index is None else str(duration_index),
    }
    stats_path = out_path.with_suffix(".stats.json")
    stats_tmp = stats_path.with_suffix(stats_path.suffix + ".tmp")
    with stats_tmp.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    stats_tmp.replace(stats_path)
    return stats
