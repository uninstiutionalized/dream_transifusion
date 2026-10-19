#!/usr/bin/env python3
"""Freeze the existing CFM baseline with Emilia-only, uniform-utterance draws.

Use the baseline's actual source snapshot, not today's mutable working tree.
Keep duration grouping, filtering, degradation, frame caps and optimizer intact.
"""
import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import shutil

import yaml


def make_recipe(recipe):
    result = copy.deepcopy(recipe)
    sources = []
    for source in recipe['clean_sources']:
        if not source['name'].startswith('emilia_'):
            if not source['name'].startswith('mls_'):
                raise ValueError(f"Unexpected baseline source: {source['name']}")
            continue
        info = json.loads(Path(source['filelist']).read_text())
        if source.get('original_sample_rate', 0) < 24000:
            raise ValueError(f"Emilia source below 24 kHz: {source['name']}")
        if info['num_files'] <= 0:
            raise ValueError('Empty Emilia source')
        selected = copy.deepcopy(source)
        # P(source)=N(source)/N(total), then P(file|source)=1/N(source).
        selected['weight'] = info['num_files']
        sources.append(selected)
    if not sources:
        raise ValueError('No Emilia sources')
    result['clean_sources'] = sources
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config-output', type=Path)
    parser.add_argument('--recipe-output', type=Path)
    parser.add_argument('--world-size', type=int, choices=(1, 4, 8), default=8)
    args = parser.parse_args()
    baseline, out = args.baseline.resolve(), args.output.resolve()
    cfg = yaml.safe_load((baseline / 'config.yaml').read_text())
    original_recipe = yaml.safe_load(Path(cfg['data']['recipe']).read_text())
    recipe = make_recipe(original_recipe)
    names = {s['name'] for s in recipe['clean_sources']}
    index = json.loads(Path(cfg['data']['duration_index']).read_text())
    index['sources'] = [row for row in index['sources'] if row['name'] in names]
    if {row['name'] for row in index['sources']} != names:
        raise ValueError('Incomplete duration index')
    for row in index['sources']:
        if Path(row['durations_f32le']).stat().st_size != row['num_files'] * 4:
            raise ValueError(f"Invalid duration table: {row['name']}")
    out.mkdir(parents=True, exist_ok=False)
    source = out / 'source'
    shutil.copytree(baseline / 'source', source,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'kernel_meta'))
    # Verify byte identity for every training source file copied from the baseline.
    hashes = {}
    for path in source.rglob('*.py'):
        relative = path.relative_to(source)
        if path.read_bytes() != (baseline / 'source' / relative).read_bytes():
            raise ValueError(f'Source changed: {relative}')
        hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (source / 'data_recipe.yaml').write_text(yaml.safe_dump(recipe, sort_keys=False))
    (source / 'duration_index.json').write_text(json.dumps(index, indent=2) + '\n')
    cfg['sense_src'] = str(source / 'sense_src')
    cfg['data']['recipe'] = str(source / 'data_recipe.yaml')
    cfg['data']['duration_index'] = str(source / 'duration_index.json')
    cfg['world_size'] = args.world_size
    cfg['runtime']['save_every'] = 10000
    for stage in cfg['stages']:
        stage['degradation'] = str(source / f"degradation_{stage['name']}.yaml")
    (out / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    language_counts = defaultdict(int)
    rate_counts = defaultdict(int)
    for spec in recipe['clean_sources']:
        language_counts[spec['language']] += spec['weight']
        rate_counts[str(spec['original_sample_rate'])] += spec['weight']
    total = sum(language_counts.values())
    summary = dict(baseline=str(baseline), output=str(out), clean_files=total,
        language_counts=dict(language_counts), sample_rate_counts=dict(rate_counts),
        language_probabilities={k: v / total for k, v in language_counts.items()},
        sampling='uniform over Emilia utterances with replacement; duration grouping unchanged',
        removed_sources=[s['name'] for s in original_recipe['clean_sources'] if s['name'] not in names],
        world_size=args.world_size, frames_per_rank=cfg['batch']['frames_per_rank'],
        total_updates=cfg['stages'][-1]['target_updates'], save_every=10000,
        source_python_matches_baseline=True)
    (out / 'ablation.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'source_sha256.json').write_text(json.dumps({
        str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source.rglob('*') if p.is_file()}, indent=2) + '\n')
    for destination, value in ((args.config_output, cfg), (args.recipe_output, recipe)):
        if destination:
            if destination.exists():
                raise FileExistsError(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(yaml.safe_dump(value, sort_keys=False))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
