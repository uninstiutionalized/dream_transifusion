#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Sequence

import yaml


AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aif", ".aiff")


def is_audio_file_candidate(path: Path, normalized_exts: set[str]) -> bool:
    if path.name.startswith("._") or "__MACOSX" in path.parts:
        return False
    return path.suffix.lower() in normalized_exts


def cache_path(cache_dir: Path, paths: Sequence[str | Path], exts: Iterable[str]) -> Path:
    payload = {
        "paths": [str(Path(item).expanduser().resolve()) for item in paths],
        "exts": sorted(ext.lower() if str(ext).startswith(".") else f".{str(ext).lower()}" for ext in exts),
    }
    key = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return cache_dir / f"{key}.json"


def scan_audio_files(paths: str | Path | Sequence[str | Path], exts: Iterable[str] = AUDIO_EXTS) -> list[Path]:
    if isinstance(paths, (str, Path)):
        paths = [paths]

    normalized_exts = {ext.lower() if str(ext).startswith(".") else f".{str(ext).lower()}" for ext in exts}
    files: list[Path] = []
    for path_like in paths:
        path = Path(path_like)
        if path.is_file() and is_audio_file_candidate(path, normalized_exts):
            files.append(path)
        elif path.is_dir():
            files.extend(p for p in path.rglob("*") if p.is_file() and is_audio_file_candidate(p, normalized_exts))
    return sorted(files)


def write_cache(path: Path, files: Sequence[Path]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump({"files": [str(item) for item in files]}, f)
        os.replace(tmp_path, path)
    except OSError as exc:
        print(f"[filelist-cache] warning: could not write cache {path}: {exc}")


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def prebuild_group(name: str, paths: Sequence[str], cache_dir: Path, refresh: bool) -> None:
    if not paths:
        return
    out_path = cache_path(cache_dir, paths, AUDIO_EXTS)
    if out_path.exists() and not refresh:
        with out_path.open("r", encoding="utf-8") as f:
            cached = json.load(f).get("files", [])
        normalized_exts = {ext.lower() for ext in AUDIO_EXTS}
        cached_paths = [Path(item) for item in cached]
        filtered = [path for path in cached_paths if is_audio_file_candidate(path, normalized_exts)]
        if len(filtered) != len(cached_paths):
            write_cache(out_path, filtered)
            print(
                f"[filelist-cache] {name}: filtered cached {len(cached_paths) - len(filtered):,} "
                f"non-audio sidecar file(s) -> {out_path}"
            )
        print(f"[filelist-cache] {name}: cached {len(filtered):,} files -> {out_path}")
        return

    print(f"[filelist-cache] {name}: scanning {len(paths)} path(s)")
    files = scan_audio_files(paths)
    write_cache(out_path, files)
    print(f"[filelist-cache] {name}: scanned {len(files):,} files -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prebuild Dream-GSR filelist caches before multi-GPU launch.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config).expanduser())
    cache_dir = Path(config.get("filelist_cache_dir") or "/root/Dream_GSR/cache/filelists").expanduser()
    refresh = args.refresh or bool(config.get("refresh_filelist_cache", False))

    prebuild_group("clean_audio", config.get("clean_audio") or [], cache_dir, refresh)
    prebuild_group("noise_audio", config.get("noise_audio") or [], cache_dir, refresh)
    prebuild_group("rir_audio", config.get("rir_audio") or [], cache_dir, refresh)


if __name__ == "__main__":
    main()
