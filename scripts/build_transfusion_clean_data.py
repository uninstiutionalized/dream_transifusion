#!/usr/bin/env python3
"""Strict OVRL > 3.40 inventory for the current 24 kHz Transfusion recipe.

Reuse calibrated legacy DNSMOS scores and the already audited Emilia package.
Never modify source audio or historical manifests. No model inference required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent.parent / 'dataset'
KINDS = {
    'libritts_r': ('en', 'read_speech'),
    'dns_read_speech': ('en', 'read_speech'),
    'vctk': ('en', 'read_speech'),
    'expresso': ('en', 'expressive_speech'),
    'dns_emotional': ('en', 'emotional_speech'),
    'dns_vocalset': ('und', 'singing_and_vocalization'),
}


def read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    temp.replace(path)


def audio_info(path):
    info = sf.info(str(path))
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(f'Invalid audio header: {path}')
    return info.samplerate, info.frames / info.samplerate


def expresso_splits():
    result = {}
    for split in ('train', 'dev', 'test'):
        lines = (DATA / 'expresso/splits' / f'{split}.txt').read_text().splitlines()
        result[split] = {x.split('\t')[0] for x in lines if x and not x.startswith('#')}
    return result


def split_rejection(source, rel, splits):
    if source == 'libritts_r' and not rel.startswith(('train-clean-100/', 'train-clean-360/', 'train-other-500/')):
        return 'held_out'
    if source == 'expresso':
        stem = Path(rel).stem
        if 'longform' in Path(rel).parts:
            return 'shared_train_eval_longform'
        if stem in splits['dev'] or stem in splits['test']:
            return 'held_out_or_shared_train_eval_recording'
        if stem not in splits['train'] and '/singing/' not in rel:
            return 'not_official_train'
    return None


def legacy_source(spec, out, splits, executor, supplemental):
    name = spec['name']
    language, category = KINDS[name]
    parent = read_json(spec['filelist'])
    root = Path(read_json(ROOT / 'configs/manifests' / f'{name}.json')['root'])
    rels = [str((Path(parent['root']) / x).relative_to(root)) for x in parent['files']]
    if len(set(rels)) != len(rels):
        raise ValueError(f'Duplicate inventory paths in {name}')
    score_path = ROOT / 'outputs/dnsmos_clean_speech/by_source' / name / 'dnsmos.csv'
    scores = {}
    with score_path.open() as handle:
        for row in csv.DictReader(handle):
            key = row['utt_id']
            if key in scores:
                raise ValueError(f'Duplicate score: {name}/{key}')
            scores[key] = float(row['OVRL'])
    added = 0
    for row in supplemental:
        if row['source'] == name:
            key = row['utt_id']
            if key in scores and math.isfinite(scores[key]):
                raise ValueError(f'Supplemental score would override existing score: {name}/{key}')
            scores[key] = float(row['OVRL'])
            added += 1
    missing = [x for x in rels if x not in scores or not math.isfinite(scores[x])]
    if missing:
        raise ValueError(f'Complete DNSMOS coverage required: {name}, missing {len(missing)}, {missing[:3]}')
    rejected = Counter()
    kept = []
    for rel in rels:
        reason = split_rejection(name, rel, splits)
        if reason:
            rejected[reason] += 1
        elif rel not in scores:
            rejected['missing_score'] += 1
        elif not math.isfinite(scores[rel]) or scores[rel] <= 3.40:
            rejected['ovrl_not_strictly_above_3_40'] += 1
        else:
            kept.append(rel)
    seconds = []
    rates = Counter()
    audit_path = out / f'{name}.retained.tsv'
    with audit_path.open('w') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(['relative_path', 'OVRL', 'sample_rate', 'duration_seconds'])
        for rel, (rate, duration) in zip(kept, executor.map(audio_info, (root / x for x in kept))):
            if rate != spec['original_sample_rate'] or rate < 24000:
                raise ValueError(f'Unexpected original sample rate: {root / rel}: {rate}')
            seconds.append(duration)
            rates[rate] += 1
            writer.writerow([rel, scores[rel], rate, duration])
    hours = math.fsum(seconds) / 3600
    manifest_path = out / f'{name}.json'
    write_json(manifest_path, dict(name=name, root=str(root), language=language, category=category,
        num_files=len(kept), duration_hours=hours, duration_hours_source='audio headers: frames/sample_rate',
        quality_rule='calibrated DNSMOS OVRL > 3.40', files=kept))
    report = dict(name=name, language=language, category=category, input_files=len(rels),
        retained_files=len(kept), hours=hours, rejected=dict(rejected), sample_rates=dict(rates),
        score_file=str(score_path), score_sha256=hashlib.sha256(score_path.read_bytes()).hexdigest(),
        supplemented_scores=added, missing_scores=0,
        minimum_ovrl=min((scores[x] for x in kept), default=None), filelist=str(manifest_path),
        retained_audit=str(audit_path))
    print(json.dumps(report), flush=True)
    if not kept:
        return None, report
    return dict(name=name, type='files', filelist=str(manifest_path), language=language, category=category,
        original_sample_rate=spec['original_sample_rate'], weight=hours), report


def emilia_sources(package):
    prepared = package / 'prepared'
    audit = read_json(prepared / 'audit/audio_audit.json')
    metadata_audit = read_json(prepared / 'audit/metadata_audit.json')
    if audit['status'] != 'ok' or metadata_audit['status'] != 'ok':
        raise ValueError('Emilia package audit did not pass')
    config = yaml.safe_load((prepared / 'emilia_all_languages_24k.yaml').read_text())
    specs, reports = [], []
    for language in ('de', 'en', 'fr', 'ja', 'ko', 'zh'):
        index = read_json(prepared / 'duration_index' / f'emilia_{language}.durations.json')
        durations = index['durations']
        language_count, language_hours = 0, []
        for original in config['clean_sources']:
            if original['language'] != language:
                continue
            spec = dict(original)
            manifest = read_json(spec['filelist'])
            if Path(manifest['root']) != package / 'audio' or manifest['num_files'] != len(manifest['files']):
                raise ValueError(f'Invalid Emilia manifest: {spec}')
            # pop checks exact disjoint union across all sample rates, including duplicates.
            hours = math.fsum(durations.pop(x) for x in manifest['files']) / 3600
            rate = str(spec['original_sample_rate'])
            count = len(manifest['files'])
            if count != audit['languages'][language.upper()]['sample_rates'][rate]:
                raise ValueError(f'Emilia count differs from full header audit: {spec}')
            if not all(x.startswith(language.upper() + '/') for x in manifest['files']):
                raise ValueError(f'Emilia language mismatch: {spec}')
            spec.update(weight=hours, category='in_the_wild_speech')
            specs.append(spec)
            reports.append(dict(name=spec['name'], language=language, category=spec['category'],
                retained_files=count, hours=hours, original_sample_rate=int(rate), filelist=spec['filelist'],
                minimum_ovrl=metadata_audit['languages'][language.upper()]['dnsmos_min'],
                quality_rule='Already filtered Emilia; accepted unchanged, no rescoring/refiltering',
                duration_index=str(prepared / 'duration_index' / f'emilia_{language}.durations.json')))
            language_count += count
            language_hours.append(hours)
        if durations or language_count != index['num_files'] or not math.isclose(math.fsum(language_hours), index['duration_hours'], abs_tol=1e-6):
            raise ValueError(f'Emilia duration/inventory mismatch: {language}')
        print(f'Emilia {language}: {language_count} files, {math.fsum(language_hours):.9f} h', flush=True)
    return specs, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', type=Path, default=ROOT / 'runs/sense_cfm_data_index/data_clean24k_indexed.yaml')
    parser.add_argument('--emilia', type=Path, default=DATA / 'sense_emilia_selected_20261005')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/transfusion_data_final_20261008')
    parser.add_argument('--config-out', type=Path, default=ROOT / 'configs/transfusion/data_clean24k_ovrl340_emilia.yaml')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--scores-completion', type=Path, default=ROOT / 'runs/clean_dnsmos_completion_20261008')
    parser.add_argument('--noise-summary', type=Path, default=ROOT / 'runs/nonvocal_noise_final_20261008/summary.json')
    parser.add_argument('--packed-mapping', type=Path, default=ROOT / 'runs/transfusion_emilia_packed_20261008/mapping.json')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(args.base_config.read_text())
    summary = dict(created_at=datetime.now(timezone.utc).isoformat(), base_config=str(args.base_config),
        quality_rule='DNSMOS calibrated OVRL > 3.40; no style/source exemptions; complete old-clean score coverage required',
        emilia_policy='Use already filtered six-language package unchanged; corrected duration indexes',
        sampling='Source weights equal retained hours; uniform files within each source; no language balancing',
        clean_sources=[], auxiliary_sources=[], supplemental_score_files=[])
    supplemental = []
    # Whole-model OM diagnostics are excluded. Adopt original CPU reference
    # scores and the validated hybrid scores with CPU rechecks near the cutoff.
    score_paths = list(args.scores_completion.glob('scores_cpu*.jsonl')) + list(args.scores_completion.glob('scores_final*.jsonl'))
    for path in sorted(score_paths):
        supplemental.extend(json.loads(line) for line in path.read_text().splitlines())
        summary['supplemental_score_files'].append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    noise = read_json(args.noise_summary)
    if not noise.get('complete'):
        raise ValueError('Complete noise filtering including ESC-50 before publishing the final config')
    summary['noise_content_filter'] = str(args.noise_summary)
    config['noise_sources'] = [dict(name=x['name'], type='files', filelist=x['filelist'],
        language='not_applicable', category='environmental_noise', weight=x['hours'])
        for x in noise['sources'] if x['retained_files']]
    clean = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        splits = expresso_splits()
        for spec in config['clean_sources']:
            result, report = legacy_source(spec, args.out, splits, executor, supplemental)
            summary['clean_sources'].append(report)
            if result:
                clean.append(result)
        specs, reports = emilia_sources(args.emilia)
        packed = read_json(args.packed_mapping)
        for spec in specs:
            spec['filelist'] = packed[spec['filelist']]
        for row in reports:
            row['canonical_filelist'] = row['filelist']
            row['filelist'] = packed[row['filelist']]
        clean.extend(specs)
        summary['clean_sources'].extend(reports)
        for kind in ('noise_sources', 'rir_sources'):
            for spec in config[kind]:
                manifest = read_json(spec['filelist'])
                root = Path(manifest['root'])
                hours = math.fsum(seconds for _, seconds in executor.map(audio_info, (root / x for x in manifest['files']))) / 3600
                row = dict(name=spec['name'], category=kind, language='not_applicable',
                    files=len(manifest['files']), hours=hours, filelist=spec['filelist'],
                    duration_method='audio headers: frames/sample_rate')
                summary['auxiliary_sources'].append(row)
                spec.update(language='not_applicable', category=kind)
                print(json.dumps(row), flush=True)
    by_language, by_category = {}, {}
    for field, target in [('language', by_language), ('category', by_category)]:
        for row in summary['clean_sources']:
            if not row['retained_files']:
                continue
            group = target.setdefault(row[field], dict(files=0, hours=0))
            group['files'] += row['retained_files']
            group['hours'] += row['hours']
    summary.update(by_language=by_language, by_category=by_category,
        total_clean_files=sum(x['files'] for x in by_language.values()),
        total_clean_hours=math.fsum(x['hours'] for x in by_language.values()))
    config['clean_sources'] = clean
    config['quality_rule'] = summary['quality_rule']
    config['sampling_policy'] = summary['sampling']
    config['inventory_report'] = str(args.out / 'summary.json')
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.write_text('# Generated by scripts/build_transfusion_clean_data.py\n' + yaml.safe_dump(config, sort_keys=False))
    write_json(args.out / 'summary.json', summary)
    print(json.dumps(dict(total_clean_files=summary['total_clean_files'], total_clean_hours=summary['total_clean_hours'], by_language=by_language)), flush=True)


if __name__ == '__main__':
    main()
