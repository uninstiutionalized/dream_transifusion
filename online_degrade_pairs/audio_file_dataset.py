import math
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Iterable, Sequence

import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as AF
from torch.utils.data import Dataset


DEFAULT_AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aif", ".aiff")


def is_audio_file_candidate(path: Path, normalized_exts: set[str]) -> bool:
    if path.name.startswith("._") or "__MACOSX" in path.parts:
        return False
    return path.suffix.lower() in normalized_exts


def _scan_cache_path(paths: Sequence[str | Path], exts: Iterable[str]) -> Path | None:
    cache_dir = os.environ.get("DREAM_GSR_FILELIST_CACHE_DIR")
    if not cache_dir:
        return None
    payload = {
        "paths": [str(Path(item).expanduser().resolve()) for item in paths],
        "exts": sorted(ext.lower() if str(ext).startswith(".") else f".{str(ext).lower()}" for ext in exts),
    }
    key = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return Path(cache_dir).expanduser() / f"{key}.json"


def _read_scan_cache(cache_path: Path) -> list[Path] | None:
    if os.environ.get("DREAM_GSR_REFRESH_FILELIST_CACHE") == "1":
        return None
    try:
        with cache_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        files = payload.get("files", [])
        if isinstance(files, list):
            normalized_exts = {
                ext.lower() if str(ext).startswith(".") else f".{str(ext).lower()}"
                for ext in payload.get("exts", DEFAULT_AUDIO_EXTS)
            }
            return [
                Path(item)
                for item in files
                if is_audio_file_candidate(Path(item), normalized_exts)
            ]
    except Exception:
        return None
    return None


def _write_scan_cache(cache_path: Path, files: Sequence[Path]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(f".{os.getpid()}.tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump({"files": [str(item) for item in files]}, f)
        os.replace(tmp_path, cache_path)
    except Exception:
        return


def scan_audio_files(paths: str | Path | Sequence[str | Path], exts: Iterable[str] = DEFAULT_AUDIO_EXTS) -> list[Path]:
    if isinstance(paths, (str, Path)):
        paths = [paths]

    cache_path = _scan_cache_path(paths, exts)
    if cache_path is not None:
        cached_files = _read_scan_cache(cache_path)
        if cached_files is not None:
            return cached_files

    normalized_exts = {ext.lower() if str(ext).startswith(".") else f".{str(ext).lower()}" for ext in exts}
    files: list[Path] = []
    for path_like in paths:
        path = Path(path_like)
        if path.is_file() and is_audio_file_candidate(path, normalized_exts):
            files.append(path)
        elif path.is_dir():
            files.extend(p for p in path.rglob("*") if p.is_file() and is_audio_file_candidate(p, normalized_exts))

    files = sorted(files)
    if cache_path is not None:
        _write_scan_cache(cache_path, files)
    return files


def load_audio(path: str | Path) -> tuple[torch.Tensor, int]:
    """
    Load audio as [channels, samples].

    Prefer soundfile for wav/flac/aiff so training does not depend on
    TorchCodec/FFmpeg. Fall back to torchaudio for formats not supported by
    libsndfile in the current environment.
    """
    path = str(path)
    try:
        data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        audio = torch.from_numpy(data.T.copy())
        return audio, int(sample_rate)
    except Exception as soundfile_exc:
        try:
            audio, sample_rate = torchaudio.load(path)
            return audio.to(torch.float32), int(sample_rate)
        except Exception as torchaudio_exc:
            soundfile_msg = str(soundfile_exc).splitlines()[0]
            torchaudio_msg = str(torchaudio_exc).splitlines()[0]
            raise RuntimeError(
                f"Could not load audio file {path}: "
                f"soundfile {type(soundfile_exc).__name__}: {soundfile_msg}; "
                f"torchaudio {type(torchaudio_exc).__name__}: {torchaudio_msg}"
            ) from torchaudio_exc


def convert_channels(audio: torch.Tensor, audio_channels: int) -> torch.Tensor:
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)

    if audio_channels == 1:
        return audio.mean(dim=0, keepdim=True)

    if audio_channels == 2:
        if audio.shape[0] == 1:
            return audio.repeat(2, 1)
        return audio[:2]

    raise ValueError(f"audio_channels must be 1 or 2, got {audio_channels}")


def pad_crop(
    audio: torch.Tensor,
    sample_size: int,
    sample_rate: int,
    random_crop: bool = True,
    variable_length: bool = False,
) -> tuple[torch.Tensor, dict]:
    channels, num_samples = audio.shape
    truncated = num_samples > sample_size
    max_offset = max(0, num_samples - sample_size)
    offset = random.randint(0, max_offset) if random_crop and max_offset > 0 else 0
    end = min(num_samples, offset + sample_size)
    copied = max(0, end - offset)

    if variable_length and not truncated:
        chunk = audio.clone()
        copied = num_samples
        offset = 0
    else:
        chunk = audio.new_zeros(channels, sample_size)
        chunk[:, :copied] = audio[:, offset:end]

    padding_mask = audio.new_zeros(chunk.shape[-1])
    padding_mask[:copied] = 1

    full_length = max_offset + sample_size
    metadata = {
        "sample_offset": offset,
        "seconds_start": math.floor(offset / sample_rate),
        "seconds_total": math.ceil(num_samples / sample_rate),
        "t_start": offset / full_length if full_length else 0.0,
        "t_end": (offset + sample_size) / full_length if full_length else 1.0,
        "padding_mask": padding_mask,
        "valid_length": int(copied),
        "truncated": bool(truncated),
    }
    return chunk, metadata


class AudioFileDataset(Dataset):
    """Scan local audio files and return clean, fixed-size waveform chunks."""

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        sample_rate: int,
        sample_size: int,
        audio_channels: int = 1,
        random_crop: bool = True,
        normalize: bool = True,
        variable_length: bool = False,
        exts: Iterable[str] = DEFAULT_AUDIO_EXTS,
        min_file_bytes: int = 1024,
    ) -> None:
        scanned_files = scan_audio_files(paths, exts=exts)
        self.skipped_tiny_files = [path for path in scanned_files if path.stat().st_size < min_file_bytes]
        self.files = [path for path in scanned_files if path.stat().st_size >= min_file_bytes]
        if not self.files:
            raise ValueError(f"No usable audio files found under: {paths}")

        self.sample_rate = sample_rate
        self.sample_size = sample_size
        self.audio_channels = audio_channels
        self.random_crop = random_crop
        self.normalize = normalize
        self.variable_length = bool(variable_length)
        self.max_load_attempts = min(64, max(1, len(self.files)))

    def __len__(self) -> int:
        return len(self.files)

    def _load_audio(self, path: Path) -> tuple[torch.Tensor, dict]:
        audio, in_sr = load_audio(path)
        original_num_samples = int(audio.shape[-1])
        if audio.numel() == 0 or original_num_samples == 0:
            raise RuntimeError(f"Loaded empty audio file: {path}")

        if in_sr != self.sample_rate:
            audio = AF.resample(audio, in_sr, self.sample_rate)
            if audio.numel() == 0 or int(audio.shape[-1]) == 0:
                raise RuntimeError(f"Resampling produced empty audio: {path} ({in_sr} -> {self.sample_rate})")

        audio = convert_channels(audio, self.audio_channels)
        if audio.numel() == 0 or int(audio.shape[-1]) == 0:
            raise RuntimeError(f"Channel conversion produced empty audio: {path}")

        if self.normalize:
            peak = audio.abs().amax().clamp_min(1e-8)
            audio = audio / peak

        metadata = {
            "original_sample_rate": int(in_sr),
            "target_sample_rate": int(self.sample_rate),
            "resampled": bool(in_sr != self.sample_rate),
            "original_num_samples": original_num_samples,
            "num_samples": int(audio.shape[-1]),
            "duration_seconds": original_num_samples / max(1, int(in_sr)),
        }
        return audio, metadata

    def __getitem__(self, index: int) -> dict:
        errors = []
        tried: set[int] = set()
        for attempt in range(self.max_load_attempts):
            if attempt == 0:
                candidate_index = index % len(self.files)
            else:
                candidate_index = random.randrange(len(self.files))
                for _ in range(8):
                    if candidate_index not in tried:
                        break
                    candidate_index = random.randrange(len(self.files))

            tried.add(candidate_index)
            path = self.files[candidate_index]
            try:
                clean, audio_metadata = self._load_audio(path)
                break
            except Exception as exc:
                errors.append(f"{path}: {exc}")
        else:
            sample_errors = "\n".join(errors[:8])
            raise RuntimeError(
                f"Failed to load a valid audio sample after {self.max_load_attempts} attempts. "
                f"First errors:\n{sample_errors}"
            )

        clean, metadata = pad_crop(
            clean,
            sample_size=self.sample_size,
            sample_rate=self.sample_rate,
            random_crop=self.random_crop,
            variable_length=self.variable_length,
        )
        metadata.update(audio_metadata)
        metadata["path"] = str(path)

        return {
            "clean": clean.clamp(-1, 1),
            "metadata": metadata,
        }
