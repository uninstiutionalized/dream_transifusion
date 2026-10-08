"""JSON filelist manifest load/save helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


@dataclass
class FileListManifest:
    name: str
    root: Path
    files: Sequence[str]
    num_files: int | None = None
    duration_hours: float | None = None
    duration_hours_source: str | None = None
    extra: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        if self.num_files is None:
            self.num_files = len(self.files)
        elif int(self.num_files) != len(self.files):
            raise ValueError(
                f"Manifest {self.name!r}: num_files={self.num_files} != len(files)={len(self.files)}"
            )

    def __len__(self) -> int:
        return len(self.files)

    def resolve(self, index: int) -> Path:
        return self.root / self.files[index]

    def validate_sample_paths(self, manifest_path: str | Path) -> None:
        """Catch absent corpora before loading models; this is not a full audit."""
        indices = sorted({0, len(self.files) // 2, len(self.files) - 1})
        missing = [self.resolve(i) for i in indices if not self.resolve(i).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Audio source {self.name!r} is not ready: {len(missing)}/{len(indices)} "
                f"sampled manifest paths are missing. Manifest: {manifest_path}; "
                f"root: {self.root}; examples: {[str(p) for p in missing]}. "
                "Restore the referenced corpus or correct its root/filelist before training. "
                "No missing samples have been filtered."
            )

    def to_dict(self) -> dict[str, Any]:
        from .packed_paths import PackedRelativePaths
        if isinstance(self.files, PackedRelativePaths):
            return dict(self.files.info, root=str(self.root), name=self.name)
        payload: dict[str, Any] = {
            "name": self.name,
            "root": str(self.root),
            "num_files": len(self.files),
        }
        if self.duration_hours is not None:
            payload["duration_hours"] = self.duration_hours
        if self.duration_hours_source is not None:
            payload["duration_hours_source"] = self.duration_hours_source
        if self.extra:
            for key, value in self.extra.items():
                if key not in payload and key != "files":
                    payload[key] = value
        payload["files"] = list(self.files)
        return payload


def load_filelist_manifest(path: str | Path) -> FileListManifest:
    path = Path(path).expanduser()
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Manifest must be a JSON object: {path}")

    name = str(payload.get("name") or path.stem)
    root = payload.get("root")
    files = payload.get("files")
    if root is None:
        raise ValueError(f"Manifest missing required 'root': {path}")
    if payload.get('format') == 'packed_paths_v1':
        from .packed_paths import PackedRelativePaths
        normalized_files = PackedRelativePaths(path)
    elif not isinstance(files, list) or not files:
        raise ValueError(f"Manifest missing non-empty 'files' list: {path}")
    else:
        normalized_files = []
        for item in files:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Manifest {path} has invalid file entry: {item!r}")
            normalized_files.append(item.replace("\\", "/"))

    reserved = {"name", "root", "files", "num_files", "duration_hours", "duration_hours_source"}
    extra = {key: value for key, value in payload.items() if key not in reserved}
    return FileListManifest(
        name=name,
        root=Path(str(root)).expanduser(),
        files=normalized_files,
        num_files=payload.get("num_files"),
        duration_hours=payload.get("duration_hours"),
        duration_hours_source=payload.get("duration_hours_source"),
        extra=extra or None,
    )


def save_filelist_manifest(manifest: FileListManifest, path: str | Path) -> None:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(path)


def build_manifest_from_files(
    name: str,
    root: str | Path,
    relative_files: Sequence[str],
    duration_hours: float | None = None,
    duration_hours_source: str | None = None,
    **extra: Any,
) -> FileListManifest:
    root_path = Path(root).expanduser().resolve()
    files = [str(item).replace("\\", "/") for item in relative_files]
    if duration_hours_source is None and duration_hours is not None:
        duration_hours_source = "provided"
    return FileListManifest(
        name=name,
        root=root_path,
        files=files,
        duration_hours=duration_hours,
        duration_hours_source=duration_hours_source,
        extra=dict(extra) if extra else None,
    )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
