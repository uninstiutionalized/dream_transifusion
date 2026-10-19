#!/usr/bin/env python3
"""Index existing clean durations in manifest order, without decoding audio."""
from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/data/archive/emilia_mls_ovrl340_duration_lang721.yaml')
    parser.add_argument('--inventory', type=Path, default=ROOT / 'runs/transfusion_emilia_mls_lang721_20261008/summary.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/transfusion_clean_durations_20261008')
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    recipe = yaml.safe_load(args.config.read_text())
    inventory = json.loads(args.inventory.read_text())
    specs = {s['name']: s for s in recipe['clean_sources']}
    rows = inventory['clean_sources']
    if len(rows) != len(specs) or {r['name'] for r in rows} != set(specs):
        raise ValueError('Inventory differs from config')
    groups = defaultdict(list)
    for row in rows:
        groups[row['duration_index']].append(row)
    output = dict(format='ordered_durations_f32le_v1', config=str(args.config.resolve()),
                  inventory=str(args.inventory.resolve()), sources=[])
    for path, group in groups.items():
        if Path(path).suffix == '.json':
            durations = json.loads(Path(path).read_text())['durations']
        else:
            with Path(path).open() as handle:
                durations = {r['relative_path']: float(r['duration_seconds'])
                             for r in csv.DictReader(handle, delimiter='\t')}
        for row in group:
            spec = specs[row['name']]
            descriptor = json.loads(Path(spec['filelist']).read_text())
            manifest_path = Path(row['canonical_filelist'])
            raw = manifest_path.read_bytes()
            if (descriptor.get('format') != 'packed_paths_v1'
                    or hashlib.sha256(raw).hexdigest() != descriptor['source_sha256']):
                raise ValueError(f'Manifest changed: {manifest_path}')
            paths = json.loads(raw)['files']
            del raw
            values = array.array('f')
            if values.itemsize != 4:
                raise RuntimeError('Requires 32-bit native float arrays')
            for rel in paths:
                d = float(durations[rel])
                if not math.isfinite(d) or not 0.5 <= d <= 30:
                    raise ValueError(f'Invalid retained duration: {rel}, {d}')
                values.append(d)
            if len(values) != row['retained_files'] or len(values) != descriptor['num_files']:
                raise ValueError(f'Duration count mismatch: {row["name"]}')
            if sys.byteorder != 'little':
                values.byteswap()
            target = args.output / f'{row["name"]}.f32le'
            with target.open('wb') as handle:
                values.tofile(handle)
            output['sources'].append(dict(name=row['name'], num_files=len(values),
                filelist=str(Path(spec['filelist']).resolve()), source_sha256=descriptor['source_sha256'],
                durations_f32le=str(target), duration_index=path,
                duration_sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
            print('PACKED_DURATIONS', row['name'], len(values), flush=True)
        del durations
    output['total_files'] = sum(r['num_files'] for r in output['sources'])
    (args.output / 'index.json').write_text(json.dumps(output, indent=2) + '\n')
    print('DURATION_INDEX_READY', output['total_files'], args.output / 'index.json', flush=True)


if __name__ == '__main__':
    main()
