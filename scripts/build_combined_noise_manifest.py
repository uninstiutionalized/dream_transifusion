#!/usr/bin/env python3
"""Build the active combined noise manifest without ESC-50.

The component manifests may use different roots.  The combined manifest uses
the common dataset root and stores all entries relative to it, so the regular
filelist loader can consume one manifest without special source handling.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


DATA = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset')
REPO = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get('files'), list):
        raise ValueError(f'invalid filelist manifest: {path}')
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=DATA)
    parser.add_argument('--output', type=Path,
                        default=DATA / 'noise_full_20261015' / 'noise_all_no_esc50.json')
    parser.add_argument('--check-files', action='store_true',
                        help='verify every combined relative path exists')
    args = parser.parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    components = [
        ('dns_noise', REPO / 'runs/nonvocal_noise_final_20261008/dns_noise.json'),
        ('demand_48k', REPO / 'runs/nonvocal_noise_final_20261008/demand_48k.json'),
        ('esc_us_no_speech', dataset_root / 'ESC-US/esc_us_no_speech.json'),
        ('sound_of_traffic', dataset_root / 'Sound_of_Traffic/sound_of_traffic_field.json'),
    ]
    files: list[str] = []
    sources: list[dict] = []
    seen: set[str] = set()
    for name, manifest_path in components:
        manifest_path = manifest_path.resolve()
        payload = load(manifest_path)
        source_root = Path(str(payload['root'])).expanduser().resolve()
        normalized: list[str] = []
        for entry in payload['files']:
            absolute = (source_root / str(entry)).resolve()
            try:
                relative = absolute.relative_to(dataset_root).as_posix()
            except ValueError as error:
                raise ValueError(
                    f'{manifest_path}: file is outside dataset root: {absolute}'
                ) from error
            if relative in seen:
                raise ValueError(f'duplicate combined noise path: {relative}')
            seen.add(relative)
            normalized.append(relative)
        if args.check_files:
            missing = [dataset_root / rel for rel in normalized if not (dataset_root / rel).is_file()]
            if missing:
                raise FileNotFoundError(
                    f'{name}: {len(missing)} missing files, examples: {missing[:3]}'
                )
        files.extend(normalized)
        sources.append({
            'name': name,
            'manifest': str(manifest_path),
            'num_files': len(normalized),
            'duration_hours': float(payload.get('duration_hours', 0.0)),
            'selection': payload.get('selection'),
        })
    total_hours = sum(source['duration_hours'] for source in sources)
    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'name': 'noise_all_no_esc50',
        'root': str(dataset_root),
        'num_files': len(files),
        'duration_hours': total_hours,
        'duration_hours_source': 'sum of component manifest durations',
        'created_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'selection': (
            'active DNS nonvocal + DEMAND 48 kHz + ESC-US with explicit speech '
            'metadata removed + Sound of Traffic development field recordings; '
            'ESC-50 excluded'
        ),
        'sources': sources,
        'files': files,
    }
    temporary = output.with_suffix(output.suffix + '.partial')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(output)
    print(json.dumps({
        'output': str(output),
        'num_files': payload['num_files'],
        'duration_hours': payload['duration_hours'],
        'sources': sources,
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
