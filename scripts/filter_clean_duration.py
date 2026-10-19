#!/usr/bin/env python3
"""Filter current Emilia/MLS clean manifests using existing duration indexes.

Keep 0.5 <= duration <= 30 seconds, without a boundary tolerance or rescoring.
Noise/RIR and source audio are never modified. Write new manifests only for
sources whose membership changes, and preserve all historical inventories.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from build_transfusion_clean_data import ROOT, read_json, write_json
from pack_transfusion_manifests import pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/data/archive/emilia_mls_ovrl340.yaml')
    parser.add_argument('--inventory', type=Path, default=ROOT / 'runs/transfusion_emilia_mls_20261008/summary.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/transfusion_emilia_mls_duration_20261008')
    parser.add_argument('--config-output', type=Path, default=ROOT / 'configs/data/archive/emilia_mls_ovrl340_duration.yaml')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.config_output.exists():
        raise FileExistsError(args.config_output)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'packed').mkdir()
    original = yaml.safe_load(args.config.read_text())
    config = copy.deepcopy(original)
    parent = read_json(args.inventory)
    inventory = {r['name']: r for r in parent['clean_sources']}
    if set(inventory) != {s['name'] for s in config['clean_sources']}:
        raise ValueError('Inventory does not match config')
    report = dict(created_at=datetime.now(timezone.utc).isoformat(),
        parent_config=str(args.config.resolve()), parent_inventory=str(args.inventory.resolve()),
        config=str(args.config_output.resolve()), clean_sources=[],
        duration_rule='0.5 <= indexed original duration_seconds <= 30.0; both endpoints included',
        duration_policy='Use existing duration indexes exactly; no tolerance or near-boundary decoding',
        sampling='Source weights equal retained hours; uniform files within source; no language balancing',
        quality_rule=parent['quality_rule'], noise_sources=config['noise_sources'], rir_sources=config['rir_sources'])
    groups = defaultdict(list)
    for spec in config['clean_sources']:
        name = spec['name']
        if name.startswith('emilia_'):
            key = inventory[name]['duration_index']
        elif name.startswith('mls_'):
            key = inventory[name]['retained_audit']
        else:
            raise ValueError(f'Unsupported duration inventory: {name}')
        groups[key].append(spec)
    for index_path, specs in groups.items():
        is_emilia = specs[0]['name'].startswith('emilia_')
        if is_emilia:
            index = read_json(index_path)
            durations = index['durations']
            if len(durations) != index['num_files'] or index['unit'] != 'seconds':
                raise ValueError(f'Invalid duration index: {index_path}')
        else:
            durations = {}
            with Path(index_path).open() as handle:
                for row in csv.DictReader(handle, delimiter='\t'):
                    if row['relative_path'] in durations:
                        raise ValueError(f'Duplicate duration: {row["relative_path"]}')
                    durations[row['relative_path']] = float(row['duration_seconds'])
        for spec in specs:
            before = inventory[spec['name']]
            manifest_path = Path(before['canonical_filelist'])
            manifest = read_json(manifest_path)
            descriptor = read_json(spec['filelist'])
            if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != descriptor['source_sha256']:
                raise ValueError(f'Canonical manifest changed: {manifest_path}')
            if len(manifest['files']) != before['retained_files'] or len(manifest['files']) != descriptor['num_files']:
                raise ValueError(f'Manifest count mismatch: {spec["name"]}')
            kept, seconds, rejected = [], [], []
            rejected_path = args.output / f'{spec["name"]}.excluded.tsv'
            for rel in manifest['files']:
                duration = float(durations.pop(rel))  # Also rejects missing/duplicate entries.
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f'Invalid duration: {rel}, {duration}')
                if duration < 0.5 or duration > 30.0:
                    rejected.append((rel, duration, 'shorter_than_0.5s' if duration < 0.5 else 'longer_than_30s'))
                else:
                    kept.append(rel)
                    seconds.append(duration)
            hours = math.fsum(seconds) / 3600
            removed_hours = math.fsum(row[1] for row in rejected) / 3600
            if not math.isclose(hours + removed_hours, before['hours'], abs_tol=1e-7):
                raise ValueError(f'Duration reconciliation failed: {spec["name"]}')
            with rejected_path.open('w') as handle:
                writer = csv.writer(handle, delimiter='\t')
                writer.writerow(['relative_path', 'duration_seconds', 'reason'])
                writer.writerows(rejected)
            result = dict(name=spec['name'], language=spec['language'], category=spec['category'],
                before_files=before['retained_files'], before_hours=before['hours'],
                retained_files=len(kept), hours=hours,
                excluded_files=len(rejected), excluded_hours=removed_hours,
                excluded_short_files=sum(row[1] < 0.5 for row in rejected),
                excluded_long_files=sum(row[1] > 30 for row in rejected),
                duration_min=min(seconds, default=None), duration_max=max(seconds, default=None),
                at_lower_boundary=sum(d == 0.5 for d in seconds), at_upper_boundary=sum(d == 30 for d in seconds),
                duration_index=index_path, excluded_audit=str(rejected_path),
                canonical_filelist=str(manifest_path), filelist=spec['filelist'])
            if rejected and kept:
                new_path = args.output / f'{spec["name"]}.json'
                manifest.update(name=spec['name'], files=kept, num_files=len(kept), duration_hours=hours,
                    duration_filter=report['duration_rule'], parent_manifest=str(manifest_path))
                write_json(new_path, manifest)
                spec['filelist'] = pack(new_path, args.output / 'packed')
                result.update(filelist=spec['filelist'], canonical_filelist=str(new_path))
            spec['weight'] = hours
            report['clean_sources'].append(result)
            print('DURATION_FILTER', spec['name'], 'kept', len(kept), 'removed', len(rejected),
                  'range', result['duration_min'], result['duration_max'], flush=True)
        if durations:
            raise ValueError(f'Duration index has unconsumed paths: {index_path}, {len(durations)}')
    config['clean_sources'] = [s for s in config['clean_sources'] if s['weight'] > 0]
    total = math.fsum(r['hours'] for r in report['clean_sources'])
    for grouping in ('dataset', 'language'):
        aggregate = {}
        for row in report['clean_sources']:
            key = ('Emilia' if row['name'].startswith('emilia_') else 'MLS') if grouping == 'dataset' else row['language']
            group = aggregate.setdefault(key, dict(files=0, hours=0.0, excluded_files=0, excluded_hours=0.0))
            group['files'] += row['retained_files']
            group['hours'] += row['hours']
            group['excluded_files'] += row['excluded_files']
            group['excluded_hours'] += row['excluded_hours']
        for group in aggregate.values():
            group['sampling_probability'] = group['hours'] / total
        report['by_' + grouping] = aggregate
    report.update(total_clean_files=sum(r['retained_files'] for r in report['clean_sources']),
        total_clean_hours=total, excluded_files=sum(r['excluded_files'] for r in report['clean_sources']),
        excluded_hours=math.fsum(r['excluded_hours'] for r in report['clean_sources']))
    assert config['noise_sources'] == original['noise_sources'] and config['rir_sources'] == original['rir_sources']
    write_json(args.output / 'summary.json', report)
    args.config_output.write_text(
        '# Emilia + MLS clean: calibrated OVRL >3.40 and indexed duration in [0.5, 30] seconds.\n'
        '# Noise/RIR unchanged. Source weights = retained hours; uniform files within source.\n'
        f'# Inventory: {args.output / "summary.json"}\n' + yaml.safe_dump(config, sort_keys=False))
    print('DURATION_FILTER_COMPLETE', report['total_clean_files'], total, 'excluded', report['excluded_files'], flush=True)


if __name__ == '__main__':
    main()
