import math
import random
from pathlib import Path
from typing import Iterable, Sequence

import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as AF
from torch.utils.data import Dataset


DEFAULT_AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aif", ".aiff")


def scan_audio_files(paths: str | Path | Sequence[str | Path], exts: Iterable[str] = DEFAULT_AUDIO_EXTS) -> list[Path]:
    if isinstance(paths, (str, Path)):
        paths = [paths]

    normalized_exts = {ext.lower() if str(ext).startswith(".") else f".{str(ext).lower()}" for ext in exts}
    files: list[Path] = []
    for path_like in paths:
        path = Path(path_like)
        if path.is_file() and path.suffix.lower() in normalized_exts:
            files.append(path)
        elif path.is_dir():
            files.extend(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in normalized_exts)

    return sorted(files)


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
    except Exception:
        audio, sample_rate = torchaudio.load(path)
        return audio.to(torch.float32), int(sample_rate)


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
) -> tuple[torch.Tensor, dict]:
    channels, num_samples = audio.shape
    max_offset = max(0, num_samples - sample_size)
    offset = random.randint(0, max_offset) if random_crop and max_offset > 0 else 0

    chunk = audio.new_zeros(channels, sample_size)
    end = min(num_samples, offset + sample_size)
    copied = max(0, end - offset)
    chunk[:, :copied] = audio[:, offset:end]

    padding_mask = audio.new_zeros(sample_size)
    padding_mask[:copied] = 1

    full_length = max_offset + sample_size
    metadata = {
        "sample_offset": offset,
        "seconds_start": math.floor(offset / sample_rate),
        "seconds_total": math.ceil(num_samples / sample_rate),
        "t_start": offset / full_length if full_length else 0.0,
        "t_end": (offset + sample_size) / full_length if full_length else 1.0,
        "padding_mask": padding_mask,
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
        exts: Iterable[str] = DEFAULT_AUDIO_EXTS,
    ) -> None:
        self.files = scan_audio_files(paths, exts=exts)
        if not self.files:
            raise ValueError(f"No audio files found under: {paths}")

        self.sample_rate = sample_rate
        self.sample_size = sample_size
        self.audio_channels = audio_channels
        self.random_crop = random_crop
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.files)

    def _load_audio(self, path: Path) -> torch.Tensor:
        audio, in_sr = load_audio(path)

        if in_sr != self.sample_rate:
            audio = AF.resample(audio, in_sr, self.sample_rate)

        audio = convert_channels(audio, self.audio_channels)

        if self.normalize:
            peak = audio.abs().amax().clamp_min(1e-8)
            audio = audio / peak

        return audio

    def __getitem__(self, index: int) -> dict:
        path = self.files[index]
        clean = self._load_audio(path)
        clean, metadata = pad_crop(
            clean,
            sample_size=self.sample_size,
            sample_rate=self.sample_rate,
            random_crop=self.random_crop,
        )
        metadata["path"] = str(path)

        return {
            "clean": clean.clamp(-1, 1),
            "metadata": metadata,
        }
