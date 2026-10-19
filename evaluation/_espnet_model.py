"""Helpers for loading unpacked ESPnet Hugging Face model directories."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any


def _absolutize_existing_model_paths(
    value: Any,
    model_root: Path,
    *,
    field_name: str | None = None,
) -> Any:
    """Rewrite model-relative paths recursively without changing other strings."""

    # Some ESPnet configs embed the complete tokenizer vocabulary as a list.
    # Vocabulary entries are semantic tokens, never filesystem paths. In
    # particular, Path(".") resolves to model_root and used to corrupt the "."
    # token into the absolute model directory.
    if field_name == "token_list" and isinstance(value, (list, tuple)):
        return value
    if isinstance(value, dict):
        return {
            key: _absolutize_existing_model_paths(
                item,
                model_root,
                field_name=str(key),
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _absolutize_existing_model_paths(
                item,
                model_root,
                field_name=field_name,
            )
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _absolutize_existing_model_paths(
                item,
                model_root,
                field_name=field_name,
            )
            for item in value
        )
    if isinstance(value, str):
        if not value.strip() or value in {".", ".."}:
            return value
        candidate = Path(value).expanduser()
        if not candidate.is_absolute() and (model_root / candidate).exists():
            return str((model_root / candidate).resolve())
    return value


def load_local_espnet_model_arguments(model_root: str | Path) -> dict[str, str]:
    """Prepare inference arguments for an unpacked ESPnet model tree.

    ESPnet's model-zoo downloader accepts a remote tag or an archive, but not a
    Hugging Face snapshot that has already been expanded to a directory. This
    helper reads its ``meta.yaml`` and writes temporary config copies with model-
    relative resource paths made absolute. The downloaded model is not modified.
    """

    import yaml

    model_root = Path(model_root).expanduser().resolve()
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

    # Each OWSM worker prepares its own YAML copy.  A shared destination lets
    # concurrent NPU workers truncate/read the same large YAML and produces
    # intermittent PyYAML ``\\x00`` parse failures.
    cache_key = hashlib.sha256(
        f"{model_root}:{os.getpid()}".encode("utf-8")
    ).hexdigest()[:16]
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
