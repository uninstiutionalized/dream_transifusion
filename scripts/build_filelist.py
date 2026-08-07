#!/usr/bin/env python3
"""Build Dream GSR JSON filelist manifests from directories or URGENT-style scp files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from online_degrade_pairs.audio_file_dataset import DEFAULT_AUDIO_EXTS, scan_audio_files
from online_degrade_pairs.filelist_manifest import (
    build_manifest_from_files,
    save_filelist_manifest,
    utc_now_iso,
)


def _parse_scp(path: Path) -> list[Path]:
    files: list[Path] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Bad scp line {line_no} in {path}: {line!r}")
            files.append(Path(parts[1]).expanduser())
    return files


def _compute_duration_hours(paths: list[Path]) -> float:
    import soundfile as sf

    total = 0.0
    for path in paths:
        info = sf.info(str(path))
        total += float(info.frames) / float(info.samplerate)
    return total / 3600.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=None, help="Dataset root for relative paths.")
    parser.add_argument("--from-scp", type=Path, default=None, help="Convert utt_id path scp into a manifest.")
    parser.add_argument("--scan-root", type=Path, default=None, help="Scan this directory (defaults to --root).")
    parser.add_argument("--compute-duration", action="store_true")
    args = parser.parse_args()

    if args.from_scp is None and args.root is None and args.scan_root is None:
        parser.error("Provide --root/--scan-root or --from-scp")

    root = (args.root or args.scan_root or Path(".")).expanduser().resolve()
    absolute_files: list[Path]
    if args.from_scp is not None:
        absolute_files = _parse_scp(args.from_scp.expanduser())
        if args.root is None:
            # Infer common parent under simulation_train/clean if possible.
            try:
                root = Path(absolute_files[0]).resolve().parents[1] if absolute_files else root
            except Exception:
                pass
            root = (args.root or root).expanduser().resolve()
        relative = []
        for path in absolute_files:
            resolved = path.resolve()
            relative.append(resolved.relative_to(root).as_posix())
        extra = {"source_scp": str(args.from_scp.expanduser().resolve()), "created_at": utc_now_iso()}
    else:
        scan_root = (args.scan_root or args.root).expanduser().resolve()
        root = scan_root
        absolute_files = scan_audio_files(scan_root, exts=DEFAULT_AUDIO_EXTS)
        relative = [path.resolve().relative_to(root).as_posix() for path in absolute_files]
        extra = {"created_at": utc_now_iso()}

    duration_hours = None
    duration_source = None
    if args.compute_duration:
        duration_hours = _compute_duration_hours([root / rel for rel in relative])
        duration_source = "scanned"

    manifest = build_manifest_from_files(
        name=args.name,
        root=root,
        relative_files=relative,
        duration_hours=duration_hours,
        duration_hours_source=duration_source,
        **extra,
    )
    save_filelist_manifest(manifest, args.out)
    print(
        f"wrote {args.out} | name={manifest.name} root={manifest.root} "
        f"num_files={len(manifest)} duration_hours={manifest.duration_hours}"
    )


if __name__ == "__main__":
    main()
