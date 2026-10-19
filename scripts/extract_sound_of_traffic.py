#!/usr/bin/env python3
"""Verify and extract Sound of Traffic field recordings from split ZIP files."""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import zipfile

from download_sound_of_traffic import RECORDS, verify_file


DEFAULT_ROOT = pathlib.Path(
    "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/Sound_of_Traffic"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=pathlib.Path, default=DEFAULT_ROOT)
    parser.add_argument("--record", choices=tuple(RECORDS.values()), default="10700792")
    parser.add_argument("--locations", nargs="+", choices=[f"loc{i}" for i in range(1, 7)],
                        default=[f"loc{i}" for i in range(1, 7)])
    args = parser.parse_args()
    split = next(key for key, value in RECORDS.items() if value == args.record)
    manifest_path = args.root / f"zenodo_{args.record}_{split}_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    raw = args.root / f"zenodo_{args.record}_raw"
    extracted = args.root / f"zenodo_{args.record}_field_recordings"
    extracted.mkdir(parents=True, exist_ok=True)
    for location in args.locations:
        parts = [row for row in manifest['files'] if row['key'].startswith(location + '.')]
        if not parts:
            raise RuntimeError(f'no source archives for {location}')
        for part in parts:
            path = raw / part['key']
            if path.with_name(path.name + '.aria2').exists() or not verify_file(path, part):
                raise RuntimeError(f'incomplete/unverified archive: {path}')
        final_zip = raw / f"{location}.zip"
        marker = extracted / f'.{location}.extracted.json'
        if marker.is_file() and json.loads(marker.read_text()).get('archives') == parts:
            print(location, 'already extracted', flush=True)
            continue
        archive = final_zip
        if len(parts) > 1:
            archive = raw / f'{location}.unsplit.zip'
            if not archive.is_file():
                temporary = raw / f'{location}.unsplit.partial.zip'
                subprocess.run(['zip', '-q', '-s', '0', str(final_zip), '--out', str(temporary)], check=True)
                temporary.replace(archive)
        with zipfile.ZipFile(archive) as zipped:
            entries = []
            for member in zipped.infolist():
                # ZIP already contains locX/. Avoid locX/locX/ nesting, and
                # keep macOS resource forks out of the audio inventory.
                rel = pathlib.PurePosixPath(member.filename)
                if rel.is_absolute() or '..' in rel.parts or (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f'unsafe ZIP member: {member.filename}')
                if not rel.parts or rel.parts[0] != location or member.is_dir():
                    continue
                if rel.name.startswith('.'):
                    continue
                entries.append(member.filename)
                zipped.extract(member, extracted)  # decompression validates CRC
        marker.write_text(json.dumps({'archives': parts, 'files': entries,
                                      'integrity': 'source MD5 + ZIP CRC'}, indent=2) + '\n')
        print(location, 'ready', len(entries), extracted / location, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
