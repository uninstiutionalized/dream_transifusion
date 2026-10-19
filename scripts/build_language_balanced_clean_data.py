#!/usr/bin/env python3
"""Compile en:zh:other = 7:2:1, uniform files per group, for the old sampler.

The old sampler draws a source by weight and a file uniformly within it.
Setting w(source) = P(group) * N(source) / N(group) makes every file in that
language group equally likely, irrespective of corpus, duration, or sharding.
Inventories and noise/RIR weights are unchanged; write to new paths only.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
GROUP_PROBABILITIES = {'en': 0.7, 'zh': 0.2, 'other': 0.1}


def language_group(language):
    if not language or language in ('mixed', 'unknown', 'not_applicable'):
        raise ValueError(f'A definite speech language is required: {language!r}')
    return language if language in ('en', 'zh') else 'other'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/data/archive/emilia_mls_ovrl340_duration.yaml')
    parser.add_argument('--inventory', type=Path, default=ROOT / 'runs/transfusion_emilia_mls_duration_20261008/summary.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/transfusion_emilia_mls_lang721_20261008')
    parser.add_argument('--config-output', type=Path, default=ROOT / 'configs/data/archive/emilia_mls_ovrl340_duration_lang721.yaml')
    args = parser.parse_args()
    if args.output.exists() or args.config_output.exists():
        raise FileExistsError('Use new --output and --config-output paths; existing recipes are preserved')
    original = yaml.safe_load(args.config.read_text())
    parent = json.loads(args.inventory.read_text())
    rows = {row['name']: row for row in parent['clean_sources']}
    specs = original['clean_sources']
    if len(rows) != len(specs) or set(rows) != {s['name'] for s in specs}:
        raise ValueError('Config and inventory source membership differ')
    groups = {key: dict(files=0, hours=0.0, sampling_probability=p)
              for key, p in GROUP_PROBABILITIES.items()}
    for spec in specs:
        row = rows[spec['name']]
        descriptor = json.loads(Path(spec['filelist']).read_text())
        if (spec['language'] != row['language'] or spec['filelist'] != row['filelist']
                or descriptor['num_files'] != row['retained_files'] or row['retained_files'] <= 0):
            raise ValueError(f'Inventory mismatch: {spec["name"]}')
        group = groups[language_group(spec['language'])]
        group['files'] += row['retained_files']
        group['hours'] += row['hours']
    if any(group['files'] == 0 for group in groups.values()):
        raise ValueError('Every configured language group must have files')
    config = copy.deepcopy(original)
    report = dict(created_at=datetime.now(timezone.utc).isoformat(),
        parent_config=str(args.config.resolve()), parent_inventory=str(args.inventory.resolve()),
        config=str(args.config_output.resolve()),
        sampling='en:zh:other = 7:2:1 by expected draw count; uniform files within each group, with replacement',
        source_weight_formula='P(group) * retained_files(source) / retained_files(group)',
        quality_rule=parent['quality_rule'], duration_rule=parent['duration_rule'],
        duration_policy=parent['duration_policy'],
        total_clean_files=parent['total_clean_files'], total_clean_hours=parent['total_clean_hours'],
        language_groups=groups, clean_sources=[], by_language={},
        noise_sources=config['noise_sources'], rir_sources=config['rir_sources'])
    for spec in config['clean_sources']:
        row = copy.deepcopy(rows[spec['name']])
        key = language_group(spec['language'])
        group = groups[key]
        probability = GROUP_PROBABILITIES[key] * row['retained_files'] / group['files']
        spec['weight'] = probability
        row.update(sampling_group=key, sampling_probability=probability,
                   per_file_probability=GROUP_PROBABILITIES[key] / group['files'])
        report['clean_sources'].append(row)
        language = report['by_language'].setdefault(spec['language'], dict(files=0, hours=0.0, sampling_probability=0.0))
        language['files'] += row['retained_files']
        language['hours'] += row['hours']
        language['sampling_probability'] += probability
    for key, target in GROUP_PROBABILITIES.items():
        actual = math.fsum(row['sampling_probability'] for row in report['clean_sources'] if row['sampling_group'] == key)
        if not math.isclose(actual, target, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f'Group probability mismatch: {key}, {actual}')
    args.output.mkdir(parents=True)
    summary = args.output.resolve() / 'summary.json'
    summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    args.config_output.parent.mkdir(parents=True, exist_ok=True)
    args.config_output.write_text(
        '# Clean: en:zh:other = 7:2:1 by expected sample count; uniform files per language group.\n'
        '# Compiled for the legacy sampler: weight = P(group) * N(source) / N(group).\n'
        '# Source weights below are probabilities, NOT hours or fixed corpus shares.\n'
        '# Quality/duration-filtered membership and noise/RIR are unchanged.\n'
        f'# Inventory and probabilities: {summary}\n' + yaml.safe_dump(config, sort_keys=False))
    print('LANGUAGE_SAMPLING_READY', json.dumps(groups), flush=True)


if __name__ == '__main__':
    main()
