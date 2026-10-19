#!/usr/bin/env python3
"""Restore the old clean-source scope, strictly filter speech, retain emotion baseline.

Source audio and historical manifests are never modified. DNSMOS CSV durations
are measured at the scoring rate, not claims about original sample rates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf
import yaml

from build_transfusion_clean_data import ROOT, read_json, write_json, split_rejection, expresso_splits
from pack_transfusion_manifests import pack

PENDING = {'esd', 'expresso', 'urgent26_ears', 'dns_emotional', 'dns_vocalset'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label(name, rel, language):
    if name == 'esd':
        return ('zh' if int(rel.split('/')[0]) <= 10 else 'en'), rel.split('/')[1]
    if name == 'expresso':
        return 'en', rel.split('/')[2]
    if name == 'dns_emotional':
        return 'en', Path(rel).stem.split('_')[2]
    if name == 'dns_vocalset':
        return 'und', 'singing_vocalization_or_spoken'
    if name == 'urgent26_ears':
        return 'en', 'style_not_labeled_in_local_manifest'
    return language, 'ordinary_speech'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/mixedrate_training_data_20261008')
    parser.add_argument('--config-output', type=Path, default=ROOT / 'configs/data/archive/mixedrate_ovrl340_emilia.yaml')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'packed').mkdir()
    old_config_path = ROOT / 'configs/data/archive/en_zh_mls_612_v2.yaml'
    old_config = yaml.safe_load(old_config_path.read_text())
    current_path = ROOT / 'configs/transfusion/data_clean24k_ovrl340_emilia.yaml'
    current = yaml.safe_load(current_path.read_text())
    current_report = read_json(current['inventory_report'])
    splits = expresso_splits()
    report = dict(created_at=datetime.now(timezone.utc).isoformat(),
        old_recipe=str(old_config_path), old_recipe_sha256=digest(old_config_path),
        sampling='Source weights equal retained hours; uniform files within source; no language balancing',
        speech_rule='calibrated DNSMOS OVRL > 3.40, strictly; no extra SIG/BAK gate',
        pending_policy='Exact previous adopted memberships, no new DNSMOS filtering; user decision pending',
        duration_note='Old source hours from DNSMOS len_in_sec (16 kHz scoring); Emilia from audited duration indexes',
        original_rate_note='Decode and resample any original rate; DNSMOS sr is not the original rate',
        clean_sources=[], old_source_audit=[], pending_baseline=[], auxiliary_sources=current_report['auxiliary_sources'])
    specs = []
    for spec in old_config['clean_sources']:
        name = spec['name']
        raw_path = ROOT / 'configs/manifests' / f'{name}.json'
        raw = read_json(raw_path)
        root = Path(raw['root'])
        candidate = set(raw['files'])
        if len(candidate) != raw['num_files']:
            raise ValueError(f'Duplicate or incorrect raw inventory: {name}')
        pending = name in PENDING
        old_path = ROOT / spec['filelist']
        old = read_json(old_path)
        adopted = {str((Path(old['root']) / rel).relative_to(root)) for rel in old['files']}
        if len(adopted) != old['num_files'] or not adopted <= candidate:
            raise ValueError(f'Invalid old adopted membership: {name}')
        score_path = ROOT / 'outputs/dnsmos_clean_speech/by_source' / name / 'dnsmos.csv'
        kept = defaultdict(list)
        style_stats = defaultdict(lambda: [0, 0.0])
        rejected = Counter()
        raw_seconds = 0.0
        score_count = 0
        with score_path.open() as handle:
            for row in csv.DictReader(handle):
                rel = row['utt_id']
                if rel not in candidate:
                    raise ValueError(f'Unexpected or duplicate score: {name}/{rel}')
                candidate.remove(rel)
                ovrl, seconds = float(row['OVRL']), float(row['len_in_sec'])
                if not math.isfinite(ovrl) or not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError(f'Invalid score/duration: {name}/{rel}')
                score_count += 1
                raw_seconds += seconds
                if pending:
                    reason = None if rel in adopted else 'not_in_previous_adopted_manifest'
                else:
                    reason = split_rejection(name, rel, splits)
                    if reason is None and ovrl <= 3.40:
                        reason = 'ovrl_not_strictly_above_3_40'
                if reason:
                    rejected[reason] += 1
                    continue
                language, style = label(name, rel, spec['language'])
                kept[language].append((rel, seconds, ovrl, style))
                style_stats[(language, style)][0] += 1
                style_stats[(language, style)][1] += seconds
        if candidate:
            raise ValueError(f'Missing DNSMOS coverage: {name}, {len(candidate)}, {list(candidate)[:3]}')
        count = sum(len(rows) for rows in kept.values())
        hours = math.fsum(row[1] for rows in kept.values() for row in rows) / 3600
        if pending and count != len(adopted):
            raise ValueError(f'Lost pending baseline membership: {name}')
        audit = dict(name=name, input_files=raw['num_files'], input_hours=raw_seconds / 3600,
            previously_adopted_files=old['num_files'], previously_adopted_hours=old.get('duration_hours'),
            retained_files=count, hours=hours, rejected=dict(rejected), score_count=score_count,
            missing_scores=0, score_file=str(score_path), score_sha256=digest(score_path),
            previous_manifest=str(old_path), previous_manifest_sha256=digest(old_path),
            quality_status='pending_emotion_decision' if pending else 'strict_ovrl340')
        report['old_source_audit'].append(audit)
        if pending:
            report['pending_baseline'].append(dict(audit, by_style=[
                dict(language=lang, style=style, files=vals[0], hours=vals[1] / 3600)
                for (lang, style), vals in sorted(style_stats.items())]))
        for language, rows in sorted(kept.items()):
            rows.sort()
            source_name = f'{name}_{language}' if name == 'esd' else name
            category = ('singing_and_vocalization' if name == 'dns_vocalset' else
                        'emotional_and_expressive_pending' if pending else 'ordinary_speech')
            source_hours = math.fsum(row[1] for row in rows) / 3600
            path = out / f'{source_name}.json'
            write_json(path, dict(name=source_name, root=str(root), num_files=len(rows),
                duration_hours=source_hours, language=language, category=category,
                quality_status=audit['quality_status'], duration_hours_source=report['duration_note'],
                files=[row[0] for row in rows]))
            filelist = pack(path, out / 'packed')
            sampled_rates = []
            for index in sorted({0, len(rows) // 2, len(rows) - 1}):
                audio_path = root / rows[index][0]
                info = sf.info(audio_path)
                if info.frames <= 0:
                    raise ValueError(f'Empty audio: {audio_path}')
                sampled_rates.append(dict(path=str(audio_path), sample_rate=info.samplerate))
            audit_path = out / f'{source_name}.retained.tsv'
            with audit_path.open('w') as handle:
                writer = csv.writer(handle, delimiter='\t')
                writer.writerow(['relative_path', 'duration_seconds', 'OVRL', 'style'])
                writer.writerows(rows)
            specs.append(dict(name=source_name, type='filelist', filelist=filelist,
                language=language, category=category, weight=source_hours))
            report['clean_sources'].append(dict(name=source_name, language=language, category=category,
                quality_status=audit['quality_status'], retained_files=len(rows), hours=source_hours,
                minimum_ovrl=min(row[2] for row in rows), filelist=filelist, canonical_filelist=str(path),
                retained_audit=str(audit_path), sampled_audio_headers=sampled_rates))
        print('OLD_SOURCE', name, count, hours, audit['quality_status'], flush=True)
    # Reuse the fully audited Emilia package and its existing mmap indexes unchanged.
    for spec in current['clean_sources']:
        if not spec['name'].startswith('emilia_'):
            continue
        row = next(r for r in current_report['clean_sources'] if r['name'] == spec['name'])
        descriptor = read_json(spec['filelist'])
        if descriptor['num_files'] != row['retained_files'] or row['minimum_ovrl'] <= 3.40:
            raise ValueError(f'Emilia metadata mismatch: {spec["name"]}')
        if digest(row['canonical_filelist']) != descriptor['source_sha256']:
            raise ValueError(f'Emilia canonical manifest changed: {spec["name"]}')
        specs.append(dict(spec, type='filelist'))
        report['clean_sources'].append(dict(row, quality_status='emilia_already_filtered'))
    for grouping in ('language', 'quality_status', 'category'):
        groups = {}
        for row in report['clean_sources']:
            total = groups.setdefault(row[grouping], dict(files=0, hours=0.0))
            total['files'] += row['retained_files']
            total['hours'] += row['hours']
        report['by_' + grouping] = groups
    report['total_clean_files'] = sum(r['retained_files'] for r in report['clean_sources'])
    report['total_clean_hours'] = math.fsum(r['hours'] for r in report['clean_sources'])
    report['noise_config_source'] = str(current_path)
    config = dict(samples_per_epoch=100000, clean_sources=specs,
        noise_sources=[dict(s, type='filelist') for s in current['noise_sources']],
        rir_sources=[dict(s, type='filelist') for s in current['rir_sources']])
    write_json(out / 'summary.json', report)
    args.config_output.parent.mkdir(parents=True, exist_ok=True)
    if args.config_output.exists():
        raise FileExistsError(args.config_output)
    header = (f'# Inventory: {out / "summary.json"}\n'
              f'# Sampling: {report["sampling"]}\n'
              f'# Ordinary speech: {report["speech_rule"]}\n'
              f'# Emotional/expressive: {report["pending_policy"]}\n')
    args.config_output.write_text(header + yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    print('DATA_BUILD_COMPLETE', report['total_clean_files'], report['total_clean_hours'], flush=True)


if __name__ == '__main__':
    main()
