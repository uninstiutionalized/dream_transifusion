#!/usr/bin/env python3
"""Audit CPU G2P on whole <=10 s utterances; no training or audio mutation."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from enhance_cfm.melo_phonemes import MeloPhonemeFrontend, eligible_utterance


def sample_metadata(path, count, seed):
    """Deterministic byte-offset audit sample (not a frequency estimate)."""
    rng, rows = random.Random(seed), {}
    size = path.stat().st_size
    with path.open('rb') as handle:
        for _ in range(count * 100):
            handle.seek(rng.randrange(size))
            handle.readline()
            line = handle.readline()
            if not line:
                continue
            row = json.loads(line)
            if eligible_utterance(row['duration'], row.get('text')):
                rows[row['id']] = row
                if len(rows) == count:
                    return list(rows.values())
    raise RuntimeError(f'Could not sample {count} complete utterances from {path}')


def duration_inventory(output):
    import numpy as np
    import yaml
    parent = ROOT/'configs/data/emilia_ovrl340_noise_full.yaml'
    recipe = yaml.safe_load(parent.read_text())
    index = Path(recipe['sampling']['duration_index'])
    sources, languages = [], {}
    for source in json.loads(index.read_text())['sources']:
        durations = np.fromfile(ROOT/source['durations_f32le'], dtype='<f4')
        assert len(durations) == source['num_files']
        selected = np.flatnonzero((durations >= .5) & (durations <= 10)).astype('<u4')
        target = output/(source['name'] + '.indices.u32le')
        selected.tofile(target)
        seconds = durations[selected].astype('float64')
        row = dict(name=source['name'], parent_manifest=source['filelist'],
                   parent_source_sha256=source['source_sha256'], indices=str(target.resolve()),
                   count=len(selected), hours=float(seconds.sum()/3600),
                   min_seconds=float(seconds.min()), max_seconds=float(seconds.max()))
        sources.append(row)
        language = source['name'].split('_')[1]
        totals = languages.setdefault(language, dict(count=0, hours=0.))
        totals['count'] += row['count']
        totals['hours'] += row['hours']
    inventory = dict(parent_recipe=str(parent), duration_index=str(index),
        duration_index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
        rule='0.5 <= indexed full duration <= 10; no random cropping',
        status='duration selection only; full transcript/G2P and decoded-duration gates still required',
        sources=sources, languages=languages,
        count=sum(x['count'] for x in sources), hours=sum(x['hours'] for x in sources))
    (output/'duration_inventory.json').write_text(json.dumps(inventory, indent=2)+'\n')
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--samples-per-language', type=int, default=64)
    parser.add_argument('--frontend', choices=('g2p',), default='g2p')
    parser.add_argument('--asset-root', type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inventory = duration_inventory(out)
    metadata = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005/prepared/metadata')
    rows = []
    for i, language in enumerate(('en', 'zh', 'de', 'fr', 'ja', 'ko')):
        for row in sample_metadata(metadata/(language.upper()+'.jsonl'), args.samples_per_language, 20261203+i):
            rows.append(dict(dataset='Emilia', id=row['id'], language=language,
                             text=row['text'], duration=row['duration'], audio_path=row['audio_path']))
    urgent = json.loads((ROOT/'configs/evaluation/urgent200_manifest.json').read_text())
    for row in urgent['rows']:
        if eligible_utterance(row['duration'], row['text']):
            rows.append(dict(dataset='URGENT200<=10s', id=row['id'], language=row['language'],
                             text=row['text'], duration=row['duration'], audio_path=row['clean']))
    frontend = MeloPhonemeFrontend(args.asset_root)
    counts, failures = {}, []
    start = time.perf_counter()
    with (out/'records.jsonl').open('w') as handle:
        for i, row in enumerate(rows):
            t0 = time.perf_counter()
            result = dict(row)
            try:
                result.update(frontend(row['text'], row['language']))
                result['status'] = 'ok'
            except Exception as exc:
                result.update(status='error', error_type=type(exc).__name__, error=str(exc))
                failures.append(result)
            result['seconds'] = time.perf_counter()-t0
            key = row['dataset'] + '/' + row['language']
            group = counts.setdefault(key, Counter())
            group[result['status']] += 1
            handle.write(json.dumps(result, ensure_ascii=False)+'\n')
            handle.flush()
            if (i+1) % 32 == 0:
                print('PHONEME_AUDIT', i+1, '/', len(rows), 'failed', len(failures), flush=True)
    packages = (
        'pypinyin', 'g2p-en', 'nltk', 'jieba', 'cn2an', 'numpy', 'transformers',
        'g2pkk', 'mecab-python3', 'unidic-lite', 'gruut', 'gruut-ipa')
    versions = {name:importlib.metadata.version(name) for name in packages}
    report = dict(frontend=frontend.version, status='text_frontend_audit_only_no_model_training',
        sample_method='deterministic byte-offset sample of complete 0.5..10s Emilia utterances; all eligible URGENT200 rows',
        count=len(rows), passed=len(rows)-len(failures), failed=len(failures), groups=counts,
        failures=failures, elapsed_seconds=time.perf_counter()-start, versions=versions,
        duration_selected_count=inventory['count'], duration_selected_hours=inventory['hours'],
        warning='Conversion success is not a human-verified pronunciation accuracy score.',
        wandb_enabled=False)
    (out/'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print('PHONEME_AUDIT_COMPLETE', json.dumps({k:report[k] for k in ('count','passed','failed','elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
