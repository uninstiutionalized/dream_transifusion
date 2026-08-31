from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


def _resolve(path_like: str | Path, root: Path) -> Path:
    path = Path(path_like).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _resolve_source_paths(specs: list[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    resolved = []
    for raw in specs:
        spec = dict(raw)
        if spec.get("filelist"):
            spec["filelist"] = str(_resolve(spec["filelist"], root))
        if spec.get("paths"):
            values = spec["paths"] if isinstance(spec["paths"], (list, tuple)) else [spec["paths"]]
            spec["paths"] = [str(_resolve(value, root)) for value in values]
        if spec.get("cache_dir"):
            spec["cache_dir"] = str(_resolve(spec["cache_dir"], root))
        resolved.append(spec)
    return resolved


def _require_source_manifests(*source_groups: list[dict[str, Any]]) -> None:
    missing = [
        str(spec["filelist"])
        for specs in source_groups
        for spec in specs
        if spec.get("filelist") and not Path(spec["filelist"]).is_file()
    ]
    if missing:
        preview = "\n  ".join(missing[:10])
        suffix = "" if len(missing) <= 10 else f"\n  ... and {len(missing) - 10} more"
        raise FileNotFoundError(
            "Dream-GSR data manifests are not present on this host. Generate/copy the manifests "
            "referenced by the selected data config, or override data.data_config with your own inventory:\n  "
            f"{preview}{suffix}"
        )


def create_dream_gsr_dataloader(
    dream_gsr_root: str | Path,
    data_config: str | Path,
    degradation_config: str | Path,
    *,
    sample_rate: int,
    seconds: float,
    batch_size: int,
    num_workers: int,
    samples_per_epoch: int | None = None,
    variable_length: bool = True,
    length_bucketing: bool = True,
    length_bucket_boundaries_sec: list[float] | tuple[float, ...] = (3, 4.5, 6, 7.5, 9, 10),
    duration_index_dir: str | Path = "configs/duration_index",
    degradation_seed: int = 42,
):
    """Build the authoritative Dream-GSR V2 online pair loader for SenSE.

    Dream-GSR remains the owner of degradation and heterogeneous-source logic;
    this adapter only resolves its configs and exposes its DataLoader to SenSE.
    """

    root = Path(dream_gsr_root).expanduser().resolve()
    if not (root / "online_degrade_pairs").is_dir():
        raise FileNotFoundError(f"Dream-GSR online_degrade_pairs not found under {root}")
    root_string = str(root)
    if root_string not in sys.path:
        sys.path.insert(0, root_string)

    from online_degrade_pairs.asset_sources import build_weighted_file_pool
    from online_degrade_pairs.audio_degrader_v2 import AudioDegraderV2
    from online_degrade_pairs.degradation_policy_v2 import DegradationPolicyV2
    from online_degrade_pairs.pair_collator import create_pair_dataloader

    data_path = _resolve(data_config, root)
    degradation_path = _resolve(degradation_config, root)
    duration_root = _resolve(duration_index_dir, root)
    config = OmegaConf.to_container(OmegaConf.load(data_path), resolve=True)
    if not isinstance(config, dict):
        raise ValueError(f"Dream-GSR data config must be a mapping: {data_path}")

    clean_sources = _resolve_source_paths(list(config.get("clean_sources", [])), root)
    noise_sources = _resolve_source_paths(list(config.get("noise_sources", [])), root)
    rir_sources = _resolve_source_paths(list(config.get("rir_sources", [])), root)
    if not clean_sources:
        raise ValueError(f"Dream-GSR data config contains no clean_sources: {data_path}")
    _require_source_manifests(clean_sources, noise_sources, rir_sources)

    noise_pool = build_weighted_file_pool(noise_sources, filter_rir_names=False)
    rir_pool = build_weighted_file_pool(rir_sources, filter_rir_names=True)
    policy = DegradationPolicyV2.from_yaml(degradation_path, seed=int(degradation_seed), deterministic=False)
    degrader = AudioDegraderV2(
        policy=policy,
        sample_rate=int(sample_rate),
        audio_channels=1,
        noise_pool=noise_pool,
        rir_pool=rir_pool,
        reverb_loudness_match=True,
    )
    epoch_size = int(samples_per_epoch or config.get("samples_per_epoch", 100_000))
    return create_pair_dataloader(
        clean_sources=clean_sources,
        samples_per_epoch=epoch_size,
        sample_rate=int(sample_rate),
        sample_size=int(round(float(seconds) * int(sample_rate))),
        batch_size=int(batch_size),
        degrader=degrader,
        audio_channels=1,
        random_crop=True,
        normalize=True,
        variable_length=bool(variable_length),
        length_bucketing=bool(length_bucketing),
        length_bucket_boundaries_sec=list(length_bucket_boundaries_sec),
        duration_index_dir=duration_root if length_bucketing else None,
        shuffle=True,
        num_workers=int(num_workers),
        pin_memory=True,
        drop_last=True,
        prompt_library=None,
    )
