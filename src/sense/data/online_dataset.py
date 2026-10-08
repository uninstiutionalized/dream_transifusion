from __future__ import annotations

import glob
import json
import random
from pathlib import Path
from typing import Any, Sequence

import soundfile as sf
import torch
import torchaudio.functional as AF
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from sense.data.degradation import OnlineDegrader, WeightedAudioPool

DEFAULT_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3", ".m4a")


def _resolve(value: str, base: Path) -> str:
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else base / path)


def _scan(values: str | Sequence[str], base: Path) -> list[Path]:
    values = [values] if isinstance(values, str) else list(values)
    files: list[Path] = []
    for value in values:
        pattern = _resolve(str(value), base)
        matches = [Path(item) for item in glob.glob(pattern, recursive=True)]
        for match in matches:
            if match.is_dir():
                files.extend(path for path in match.rglob("*") if path.suffix.lower() in DEFAULT_EXTENSIONS)
            elif match.suffix.lower() in DEFAULT_EXTENSIONS:
                files.append(match)
    return sorted(set(files))


def _manifest_files(path: str | Path, base: Path) -> Sequence[Path]:
    manifest_path = Path(_resolve(str(path), base))
    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("format") == "packed_paths_v1":
        from sense.data.packed_manifest import PackedPaths
        return PackedPaths(manifest_path)
    root = Path(str(payload["root"])).expanduser()
    if not root.is_absolute():
        root = manifest_path.parent / root
    return [root / str(item) for item in payload["files"]]


def _audio_info(path: Path) -> tuple[int, int]:
    info = sf.info(str(path))
    return int(info.samplerate), int(info.frames)


def _prepare(audio: torch.Tensor, source_rate: int, target_rate: int, normalize: bool) -> torch.Tensor:
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    audio = audio.mean(0, keepdim=True).float()
    if source_rate != target_rate:
        audio = AF.resample(audio, source_rate, target_rate)
    if normalize:
        audio = audio / audio.abs().max().clamp_min(1e-8)
    return audio.clamp(-1, 1)


def _crop(audio: torch.Tensor, sample_size: int, variable_length: bool, random_crop: bool):
    valid = min(audio.shape[-1], sample_size)
    if audio.shape[-1] > sample_size:
        start = random.randint(0, audio.shape[-1] - sample_size) if random_crop else 0
        audio = audio[..., start : start + sample_size]
        valid = sample_size
    elif not variable_length and audio.shape[-1] < sample_size:
        audio = torch.nn.functional.pad(audio, (0, sample_size - audio.shape[-1]))
    return audio, valid


class FileAudioSource:
    def __init__(self, spec: dict[str, Any], base: Path, sample_rate: int, sample_size: int, min_original_sample_rate: int, variable_length: bool):
        self.name = str(spec["name"])
        self.weight = float(spec.get("weight", 1.0))
        self.sample_rate = sample_rate
        self.sample_size = sample_size
        self.variable_length = variable_length
        self.normalize = bool(spec.get("normalize", True))
        if spec.get("filelist"):
            candidates = _manifest_files(spec["filelist"], base)
        else:
            candidates = _scan(spec.get("paths", []), base)
        self.files = []
        self.rejected_low_sr = 0
        self.min_original_sample_rate = min_original_sample_rate
        declared_rate = spec.get("original_sample_rate")
        if declared_rate is not None:
            if int(declared_rate) < min_original_sample_rate:
                raise ValueError(f"Source {self.name!r} declares {declared_rate} Hz, below minimum {min_original_sample_rate} Hz")
            self.files = candidates
        else:
            for path in candidates:
                try:
                    source_rate, _ = _audio_info(path)
                except (RuntimeError, OSError):
                    continue
                if source_rate < min_original_sample_rate:
                    self.rejected_low_sr += 1
                    continue
                self.files.append(path)
        if not self.files:
            raise ValueError(f"Source {self.name!r} has no audio with original sample rate >= {min_original_sample_rate} Hz")

    def __len__(self):
        return len(self.files)

    def sample(self):
        path = random.choice(self.files)
        array, source_rate = sf.read(str(path), dtype="float32", always_2d=True)
        if int(source_rate) < self.min_original_sample_rate:
            raise RuntimeError(f"Source {self.name!r} yielded {source_rate} Hz clean audio below the configured minimum")
        audio = torch.from_numpy(array.T.copy())
        audio = _prepare(audio, int(source_rate), self.sample_rate, self.normalize)
        audio, valid = _crop(audio, self.sample_size, self.variable_length, True)
        return {"clean": audio, "metadata": {"path": str(path), "source_name": self.name, "original_sample_rate": int(source_rate), "valid_length": valid}}


class HFAudioSource:
    def __init__(self, spec: dict[str, Any], base: Path, sample_rate: int, sample_size: int, min_original_sample_rate: int, variable_length: bool):
        self.name = str(spec["name"])
        self.weight = float(spec.get("weight", 1.0))
        self.sample_rate = sample_rate
        self.sample_size = sample_size
        self.min_original_sample_rate = min_original_sample_rate
        self.variable_length = variable_length
        self.normalize = bool(spec.get("normalize", True))
        self.paths = [_resolve(str(item), base) for item in spec["paths"]]
        declared = spec.get("original_sample_rate")
        if declared is not None and int(declared) < min_original_sample_rate:
            raise ValueError(f"Source {self.name!r} declares {declared} Hz, below minimum {min_original_sample_rate} Hz")
        self.audio_column = str(spec.get("audio_column", "audio"))
        self._dataset = None

    def _load(self):
        if self._dataset is None:
            from datasets import Audio, load_dataset

            dataset = load_dataset("parquet", data_files=self.paths, split="train")
            self._dataset = dataset.cast_column(self.audio_column, Audio(sampling_rate=None))
        return self._dataset

    def __len__(self):
        return len(self._load())

    def sample(self):
        dataset = self._load()
        for _ in range(20):
            row = dataset[random.randrange(len(dataset))]
            obj = row[self.audio_column]
            source_rate = int(obj["sampling_rate"])
            if source_rate < self.min_original_sample_rate:
                continue
            audio = torch.as_tensor(obj["array"], dtype=torch.float32)
            if audio.ndim == 2 and audio.shape[0] > audio.shape[1]:
                audio = audio.T
            audio = _prepare(audio, source_rate, self.sample_rate, self.normalize)
            audio, valid = _crop(audio, self.sample_size, self.variable_length, True)
            path = str(obj.get("path") or row.get("id") or self.name)
            return {"clean": audio, "metadata": {"path": path, "source_name": self.name, "original_sample_rate": source_rate, "valid_length": valid}}
        raise RuntimeError(f"Source {self.name!r}: failed to sample >= {self.min_original_sample_rate} Hz audio after 20 attempts")


class WeightedCleanDataset(Dataset):
    def __init__(self, sources, samples_per_epoch: int):
        self.sources = sources
        self.samples_per_epoch = int(samples_per_epoch)
        total = sum(source.weight for source in sources)
        self.weights = [source.weight / total for source in sources]

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, _):
        source = random.choices(self.sources, weights=self.weights, k=1)[0]
        sample = source.sample()
        sample["metadata"]["source_weight"] = source.weight / sum(item.weight for item in self.sources)
        return sample


class PairCollator:
    def __init__(self, degrader: OnlineDegrader, variable_length: bool):
        self.degrader = degrader
        self.variable_length = variable_length

    def __call__(self, samples):
        clean, noisy, info = [], [], []
        for sample in samples:
            degraded, details = self.degrader(sample["clean"], return_info=True)
            clean.append(sample["clean"])
            noisy.append(degraded)
            info.append(details)
        lengths = torch.tensor([int(sample["metadata"].get("valid_length", item.shape[-1])) for sample, item in zip(samples, clean)], dtype=torch.long)
        width = max(item.shape[-1] for item in clean)
        def pad(items):
            return torch.stack([torch.nn.functional.pad(item, (0, width - item.shape[-1])) for item in items])
        return {"clean": pad(clean), "degraded": pad(noisy), "valid_lengths": lengths, "metadata": [x["metadata"] for x in samples], "degrade_info": info}


def _pool(specs: list[dict[str, Any]], base: Path, sample_rate: int) -> WeightedAudioPool:
    entries = []
    for spec in specs:
        files = _manifest_files(spec["filelist"], base) if spec.get("filelist") else _scan(spec.get("paths", []), base)
        entries.append((files, float(spec.get("weight", 1.0))))
    return WeightedAudioPool(entries, sample_rate)


def create_online_dataloader(data_config: str | Path, degradation_config: str | Path, *, sample_rate: int, min_original_sample_rate: int, seconds: float, batch_size: int, num_workers: int, samples_per_epoch: int | None = None, variable_length: bool = False, shuffle: bool = True):
    """Build a Dream-GSR-compatible weighted online clean/degraded loader."""
    config_path = Path(data_config).expanduser().resolve()
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    configured_root = config.get("root")
    base = Path(_resolve(str(configured_root), config_path.parent)).resolve() if configured_root else Path.cwd()
    sample_size = int(round(sample_rate * seconds))
    sources = []
    for spec in config["clean_sources"]:
        kind = str(spec.get("type", "filelist"))
        cls = HFAudioSource if kind in {"hf_parquet", "parquet"} else FileAudioSource
        sources.append(cls(spec, base, sample_rate, sample_size, min_original_sample_rate, variable_length))
    dataset = WeightedCleanDataset(sources, samples_per_epoch or int(config.get("samples_per_epoch", 100_000)))
    noise_pool = _pool(config.get("noise_sources", []), base, sample_rate)
    rir_pool = _pool(config.get("rir_sources", []), base, sample_rate)
    degrader = OnlineDegrader(degradation_config, sample_rate, noise_pool, rir_pool)
    kwargs = {"persistent_workers": True, "prefetch_factor": 2} if num_workers else {}
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True, drop_last=True, collate_fn=PairCollator(degrader, variable_length), **kwargs)
