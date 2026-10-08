#!/usr/bin/env python3
"""Compile existing DNSMOS > 3.4 manifests into the reference Transfusion mix.

Reads only explicit manifest/duration files. No audio extraction, copying, or
corpus traversal. Packed indexes are mmap-backed in spawned loader workers.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROBABILITIES = {'en': .7, 'zh': .2, 'other': .1}


def group(language):
    if not language or language in ('unknown', 'mixed'):
        raise ValueError('Each clean source must declare its language')
    return language if language in ('en', 'zh') else 'other'


def resolve(path):
    path = Path(path)
    return (ROOT / path).resolve()


def pack_source(spec, duration_dir, output):
    """Retain original durations in [0.5, 30], preserving manifest order."""
    source = resolve(spec['filelist'])
    duration_path = duration_dir / (spec['name'] + '.durations.json')
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    duration_fingerprint = hashlib.sha256(duration_path.read_bytes()).hexdigest()
    final = output / spec['name']
    descriptor = final / 'manifest.json'
    if descriptor.exists():
        previous = json.loads(descriptor.read_text())
        if (previous['parent_sha256'] != fingerprint or
                previous['parent_duration_sha256'] != duration_fingerprint):
            raise ValueError(f'Input changed; choose a new output directory: {source}')
        for key in ('path_bytes', 'offsets_u64le', 'durations_f32le'):
            if not Path(previous[key]).is_file():
                raise FileNotFoundError(previous[key])
        return previous, descriptor
    manifest = json.loads(source.read_text())
    quality = manifest.get('filter', {})
    if quality.get('operator') != '>' or quality.get('threshold') != 3.4:
        raise ValueError(f'Expected an audited DNSMOS > 3.4 manifest: {source}')
    durations = json.loads(duration_path.read_text())['durations']
    if len(durations) != len(manifest['files']):
        raise ValueError(f'Incomplete duration coverage: {spec["name"]}')
    count, offset, seconds, excluded = 0, 0, 0., 0
    digest = hashlib.sha256(str(manifest['root']).encode())
    with tempfile.TemporaryDirectory(prefix=spec['name'] + '-', dir=output) as temp:
        temp = Path(temp)
        with (temp / 'paths').open('wb') as paths, (temp / 'offsets').open('wb') as offsets, (temp / 'durations').open('wb') as table:
            offsets.write(struct.pack('<Q', 0))
            for path in manifest['files']:
                duration = float(durations[path])
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f'Invalid duration: {path}')
                if not .5 <= duration <= 30.:
                    excluded += 1
                    continue
                raw = path.encode('utf-8')
                paths.write(raw)
                offset += len(raw)
                offsets.write(struct.pack('<Q', offset))
                table.write(struct.pack('<f', duration))
                digest.update(raw + b'\0' + struct.pack('<d', duration))
                count += 1
                seconds += duration
        if not count:
            raise ValueError(f'Empty filtered source: {spec["name"]}')
        info = dict(name=spec['name'], root=manifest['root'], format='packed_paths_v1',
            num_files=count, duration_hours=seconds / 3600, excluded_duration=excluded,
            quality_rule='Inherited Emilia/MLS DNSMOS OVRL > 3.4', duration_range=[.5, 30.],
            path_bytes=str(final / 'paths'), offsets_u64le=str(final / 'offsets'),
            durations_f32le=str(final / 'durations'), source_sha256=digest.hexdigest(),
            parent_manifest=str(source), parent_sha256=fingerprint,
            parent_duration_sha256=duration_fingerprint)
        (temp / 'manifest.json').write_text(json.dumps(info, indent=2) + '\n')
        os.rename(temp, final)
    print(f'TF_DATA_PACKED {spec["name"]}: {count:,} files, {seconds / 3600:.3f} h, excluded={excluded}', flush=True)
    return info, descriptor


def atomic_json(path, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(info, indent=2) + '\n')
    temp.replace(path)


def prepare(config, output, index_path, config_output):
    recipe = yaml.safe_load(config.read_text())
    recipe = copy.deepcopy(recipe)
    output.mkdir(parents=True, exist_ok=True)
    duration_dir = resolve(recipe['duration_index_dir'])
    rows, groups = [], dict.fromkeys(PROBABILITIES, 0)
    for spec in recipe['clean_sources']:
        if not spec['name'].startswith(('emilia_', 'mls_')) or spec['type'] != 'filelist':
            raise ValueError('Only quality-filtered Emilia and MLS filelists are supported')
        info, descriptor = pack_source(spec, duration_dir, output)
        key = group(spec['language'])
        groups[key] += info['num_files']
        spec.update(filelist=str(descriptor), duration_hours=info['duration_hours'])
        rows.append(dict(name=spec['name'], language=spec['language'], filelist=str(descriptor),
            num_files=info['num_files'], source_sha256=info['source_sha256'],
            durations_f32le=info['durations_f32le'], duration_hours=info['duration_hours'],
            excluded_duration=info['excluded_duration']))
    if not all(groups.values()):
        raise ValueError('Every en/zh/other sampling group must be nonempty')
    for spec, row in zip(recipe['clean_sources'], rows):
        key = group(spec['language'])
        spec['weight'] = PROBABILITIES[key] * row['num_files'] / groups[key]
        row['sampling_probability'] = spec['weight']
    for spec in recipe['noise_sources'] + recipe['rir_sources']:
        spec['filelist'] = str(resolve(spec['filelist']))
    recipe.pop('duration_index_dir')
    atomic_json(index_path, dict(format='ordered_durations_f32le_v1', sources=rows))
    summary = dict(parent_config=str(config), language_groups=groups,
        probabilities=PROBABILITIES, sources=rows,
        num_files=sum(r['num_files'] for r in rows),
        duration_hours=math.fsum(r['duration_hours'] for r in rows))
    atomic_json(output / 'summary.json', summary)
    config_output.parent.mkdir(parents=True, exist_ok=True)
    temp = config_output.with_suffix('.yaml.tmp')
    temp.write_text('# Generated by scripts/prepare_transfusion_data.py.\n'
        '# Emilia/MLS DNSMOS > 3.4; original duration [0.5, 30] s.\n'
        '# Weights: en/zh/other = 7:2:1 expected draws, uniform files within each group.\n'
        + yaml.safe_dump(recipe, sort_keys=False))
    temp.replace(config_output)
    print('TF_DATA_READY ' + json.dumps({k: v for k, v in summary.items() if k != 'sources'}), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/data/emilia_mls_dnsmos_gt34.yaml')
    p.add_argument('--output', type=Path, default=ROOT / 'configs/manifests/transfusion_lang721')
    p.add_argument('--duration-index', type=Path, default=ROOT / 'configs/duration_index/transfusion_lang721/index.json')
    p.add_argument('--config-output', type=Path, default=ROOT / 'configs/data/emilia_mls_transfusion_lang721.yaml')
    args = p.parse_args()
    prepare(args.config.resolve(), args.output.resolve(), args.duration_index.resolve(), args.config_output.resolve())


if __name__ == '__main__':
    main()
