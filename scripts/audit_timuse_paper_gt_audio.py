"""Audit the completed paper GT/predicted-token audio without changing it."""
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / 'gse_baseline/runs/gse_baseline_urgent/timuse_paper_ft9k_clean_s3_20261129'
OLD = ROOT / 'runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2_cfg_token_only'
OUT = ROOT / 'gse_baseline/runs/gse_baseline_urgent/timuse_paper_gt_audit_20261129'


def metrics(directory):
    result = {}
    for name in ('_dnsmos', '_utmos', '_nisqa'):
        with (directory / (name + '.csv')).open() as f:
            for row in csv.DictReader(f):
                if row['filename'] == 'Average':
                    continue
                key = Path(row.pop('filename')).stem
                result.setdefault(key, {}).update({k: float(v) for k, v in row.items()})
    return result


def audio(path):
    wave, sr = sf.read(path, dtype='float32', always_2d=True)
    wave = wave.mean(axis=1)
    return {'samples': len(wave), 'sr': sr, 'seconds': len(wave) / sr,
            'peak': float(np.abs(wave).max()),
            'rms': float(np.sqrt(np.mean(wave.astype(np.float64) ** 2))),
            'rail_fraction': float(np.mean((wave >= 32767 / 32768) | (wave <= -1))),
            'near_rail_fraction': float(np.mean(np.abs(wave) >= .999)),
            'dc': float(wave.mean())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old_metrics, gt_metrics = metrics(OLD / 'eval'), metrics(GT / 'eval_ascend')
    old_manifest = {Path(row['input_path']).stem: row for row in map(json.loads, (OLD / 'manifest.jsonl').read_text().splitlines())}
    gt_manifest = {Path(row['input_path']).stem: row for row in map(json.loads, (GT / 'manifest.jsonl').read_text().splitlines())}
    rows = []
    for pair in json.loads((GT / 'pairs.json').read_text()):
        key = pair['id']
        row = {'id': key, 'duration': pair['duration'],
               'noisy': audio(pair['noisy']), 'gt': audio(GT / (key + '.wav')),
               'dream': audio(OLD / 'wav' / (key + '.wav')),
               'gt_metrics': gt_metrics[key], 'dream_metrics': old_metrics[key],
               'manifest_equal': {field: old_manifest[key].get(field) == gt_manifest[key].get(field)
                                  for field in ('num_tokens', 'num_chunks', 'input_samples', 'output_samples', 'restore_mode')}}
        rows.append(row)
    summary = {}
    for group, selected in [('all', rows), ('le10s', [r for r in rows if r['duration'] <= 10]),
                            ('gt10s', [r for r in rows if r['duration'] > 10])]:
        aggregate = {'n': len(selected)}
        for model in ('noisy', 'gt', 'dream'):
            aggregate[model] = {field + '_mean': float(np.mean([r[model][field] for r in selected]))
                                for field in ('peak', 'rms', 'rail_fraction', 'near_rail_fraction')}
            aggregate[model]['files_with_rail_samples'] = sum(r[model]['rail_fraction'] > 0 for r in selected)
        for model in ('gt', 'dream'):
            aggregate[model]['metrics'] = {field: float(np.mean([r[model + '_metrics'][field] for r in selected]))
                                           for field in selected[0][model + '_metrics']}
            ratios = [r[model]['rms'] / max(r['noisy']['rms'], 1e-12) for r in selected]
            aggregate[model]['rms_to_noisy_median'] = float(np.median(ratios))
        aggregate['manifest_mismatches'] = {field: sum(not r['manifest_equal'][field] for r in selected)
                                            for field in selected[0]['manifest_equal']}
        summary[group] = aggregate
    worst = sorted(rows, key=lambda r: r['gt_metrics']['NISQA_MOS'] - r['dream_metrics']['NISQA_MOS'])[:10]
    result = {'summary': summary, 'worst_nisqa_ids': [r['id'] for r in worst], 'rows': rows}
    (OUT / 'audio_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'summary': summary, 'worst': [{k: r[k] for k in ('id', 'duration', 'gt', 'dream')} for r in worst[:3]]}, indent=2), flush=True)


if __name__ == '__main__':
    main()
