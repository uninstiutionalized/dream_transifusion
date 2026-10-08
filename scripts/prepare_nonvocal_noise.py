#!/usr/bin/env python3
"""Classify noise by source labels and remove residual detected speech.

This is a content filter, never a DNSMOS/quality filter. Original audio is kept.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent.parent / 'dataset'
LABELS = DATA / 'noise_labels_20261008'
ESC = DATA / 'ESC-50'
ESC_VOCAL = {'crying_baby', 'sneezing', 'breathing', 'coughing', 'laughing',
             'brushing_teeth', 'snoring', 'drinking_sipping'}
HUMAN_ROOTS = ['/m/09l8g', '/m/09hlz4', '/m/01w250', '/m/0160x5', '/m/053hz1',
               '/m/07rkbfh', '/m/03qtwd', '/m/07qfr4h', '/m/04v5dt', '/t/dd00013', '/t/dd00135']
# Conservative scene-level exclusion covers diffuse crowd voices/announcements
# that a foreground-speech VAD can miss. Keep nonvocal domestic/nature/traffic
# scenes subject to the same waveform detector.
DEMAND_HUMAN_SCENES = {'OMEETING', 'PCAFETER', 'PRESTO', 'PSTATION', 'SCAFE', 'SPSQUARE',
                       'OHALLWAY', 'NFIELD', 'NPARK', 'TBUS', 'TMETRO'}


def extract_esc50():
    import pyarrow.parquet as pq
    from download_esc50 import SHARDS, REVISION
    records = []
    (ESC / 'audio').mkdir(exist_ok=True)
    official = {r['filename']: r for r in csv.DictReader((ESC / 'esc50.csv').open())}
    seen = set()
    for name, size, digest in SHARDS:
        path = ESC / 'hf' / name
        if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unverified parquet: {path}')
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                filename = row['filename']
                if Path(filename).name != filename or filename in seen:
                    raise ValueError(f'Invalid/duplicate ESC filename: {filename}')
                seen.add(filename)
                if row['category'] != official[filename]['category']:
                    raise ValueError(f'ESC category mismatch: {filename}')
                content = row.pop('audio')['bytes']
                audio_path = ESC / 'audio' / filename
                if audio_path.exists():
                    if audio_path.read_bytes() != content:
                        raise ValueError(f'Existing audio differs: {audio_path}')
                else:
                    audio_path.write_bytes(content)
                info = sf.info(io.BytesIO(content))
                row.update(path=str(audio_path), duration_seconds=info.frames / info.samplerate,
                           original_sample_rate=info.samplerate)
                records.append(row)
    if len(records) != 2000 or seen != set(official):
        raise ValueError('ESC-50 is incomplete')
    (ESC / 'extracted_metadata.json').write_text(json.dumps(dict(repository='ashraq/esc50', revision=REVISION,
        files=records), indent=2) + '\n')
    print('ESC50_EXTRACTED', len(records), flush=True)


def label_inventory(skip_esc50=False):
    ontology = {r['id']: r for r in json.loads((LABELS / 'ontology.json').read_text())}
    forbidden = set()
    def descend(key):
        if key not in forbidden:
            forbidden.add(key)
            for child in ontology[key]['child_ids']:
                descend(child)
    for key in HUMAN_ROOTS:
        descend(key)
    dns = json.loads((ROOT / 'runs/sense_cfm_data_index/noise_sources_dns_noise.json').read_text())
    wanted = {Path(x).stem for x in dns['files']}
    youtube = defaultdict(set)
    for name in ('unbalanced_train_segments.csv', 'balanced_train_segments.csv', 'eval_segments.csv'):
        with (LABELS / name).open() as handle:
            for row in csv.reader((x for x in handle if not x.startswith('#')), skipinitialspace=True):
                if len(row) == 4 and row[0] in wanted:
                    youtube[row[0]].update(row[3].split(','))
    fsd = defaultdict(set)
    for split in ('dev', 'eval'):
        with (DATA / 'FSD50K/FSD50K.ground_truth' / f'{split}.csv').open() as handle:
            for row in csv.DictReader(handle):
                fsd[row['fname']].update(row['mids'].split(','))
    rows = []
    for rel in dns['files']:
        stem = Path(rel).stem
        reasons, mids, names = [], set(), []
        if stem in youtube:
            mids.update(youtube[stem])
            provenance = 'AudioSet v1 labels (union by YouTube ID)'
        elif '_Freesound_validated_' in stem:
            prefix, rest = stem.split('_Freesound_validated_', 1)
            fsid = rest.split('_')[0]
            mids.update(fsd.get(fsid, set()))
            names.append(prefix)
            provenance = 'DNS validated filename category + available FSD50K labels'
            if prefix in {'breath_spit', 'munching', 'mislabeled_munching'}:
                reasons.append('human_mouth_or_respiratory_category')
        else:
            raise ValueError(f'Noise lacks category metadata: {stem}')
        names.extend(ontology[x]['name'] for x in sorted(mids))
        hits = mids & forbidden
        if hits:
            reasons.append('human_vocal_labels:' + ','.join(ontology[x]['name'] for x in sorted(hits)))
        rows.append(dict(source='dns_noise', path=str(Path(dns['root']) / rel), labels=names,
                         label_provenance=provenance, reasons=reasons))
    demand = json.loads((ROOT / 'runs/sense_cfm_data_index/noise_sources_demand_48k.json').read_text())
    for rel in demand['files']:
        scene = Path(rel).parent.name
        rows.append(dict(source='demand_48k', path=str(Path(demand['root']) / rel), labels=[scene],
            label_provenance='DEMAND environment names and original DEMAND.pdf',
            reasons=['human_crowd_or_announcement_scene'] if scene in DEMAND_HUMAN_SCENES else []))
    esc_rows = [] if skip_esc50 else json.loads((ESC / 'extracted_metadata.json').read_text())['files']
    for row in esc_rows:
        rows.append(dict(source='esc50', path=row['path'], labels=[row['category']],
            label_provenance='Hugging Face ashraq/esc50 and official ESC-50 category match',
            reasons=['human_vocal_or_mouth_category'] if row['category'] in ESC_VOCAL else []))
    return rows


_VAD = None


def vad_init():
    import onnxruntime as ort
    global _VAD
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    _VAD = ort.InferenceSession(str(LABELS / 'silero_vad.onnx'), sess_options=opts,
                               providers=['CPUExecutionProvider'])


def scan(row):
    import numpy as np
    from scipy.signal import resample_poly
    info = sf.info(row['path'])
    result = dict(row, duration_seconds=info.frames / info.samplerate,
                  sample_rate=info.samplerate)
    if row['reasons']:
        result.update(kept=False, vad='not_needed_category_excluded')
        return result
    audio, rate = sf.read(row['path'], dtype='float32', always_2d=True)
    audio = audio.mean(axis=1)
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype('float32')
    peak = float(np.abs(audio).max())
    if peak > 0:
        # Noise is later scaled to the chosen training SNR; do not let a quiet
        # source recording hide voices from the content detector.
        audio = audio * (0.95 / peak)
    state = np.zeros((2, 1, 128), dtype='float32')
    context = np.zeros((1, 64), dtype='float32')
    run = longest = 0
    maximum = 0.0
    for start in range(0, len(audio), 512):
        chunk = audio[start:start + 512]
        if len(chunk) < 512:
            chunk = np.pad(chunk, (0, 512 - len(chunk)))
        value = np.concatenate([context, chunk[None]], axis=1)
        probability, state = _VAD.run(None, {'input': value, 'state': state, 'sr': np.array(16000, dtype='int64')})
        probability = float(probability.reshape(-1)[0])
        context = chunk[None, -64:]
        maximum = max(maximum, probability)
        run = run + 1 if probability >= 0.5 else 0
        longest = max(longest, run)
        if longest >= 8:
            break
    speech = longest >= 8  # >=256 ms consecutive detected speech, probability >=0.5.
    result.update(kept=not speech, vad='silero_onnx_cpu', vad_max_probability=maximum,
                  vad_longest_run_seconds=longest * 512 / 16000)
    if speech:
        result['reasons'] = row['reasons'] + ['detected_speech_256ms_p0.5']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['extract', 'filter'])
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/nonvocal_noise_final_20261008')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--skip-esc50', action='store_true', help='Audit existing sources while ESC-50 downloads; rerun without this flag to finish.')
    parser.add_argument('--prior-audit', type=Path, help='Reuse waveform checks while applying the current label exclusions afresh.')
    args = parser.parse_args()
    if args.mode == 'extract':
        extract_esc50()
        return
    args.out.mkdir(parents=True, exist_ok=True)
    rows = label_inventory(args.skip_esc50)
    audit_path = args.out / 'audit.jsonl'
    previous = [json.loads(x) for x in audit_path.read_text().splitlines()] if audit_path.exists() else []
    if args.prior_audit and not audit_path.exists():
        current = {x['path']: x for x in rows}
        for line in args.prior_audit.read_text().splitlines():
            old = json.loads(line)
            new = current.get(old['path'])
            if new is None:
                continue
            if new['reasons']:
                previous.append(dict(old, **{k: v for k, v in new.items() if k != 'path'},
                                     kept=False, vad='not_needed_category_excluded'))
            elif old['vad'] == 'silero_onnx_cpu':
                previous.append(old)
            # Released label exclusions must undergo waveform detection.
        with audit_path.open('w') as handle:
            for row in previous:
                handle.write(json.dumps(row) + '\n')
    done = {x['path'] for x in previous}
    pending = [x for x in rows if x['path'] not in done]
    print('NOISE_FILTER_START', len(rows), 'pending', len(pending), 'label_excluded', sum(bool(x['reasons']) for x in rows), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=vad_init) as pool, audit_path.open('a') as handle:
        for i, result in enumerate(pool.map(scan, pending, chunksize=16)):
            handle.write(json.dumps(result) + '\n')
            previous.append(result)
            if (i + 1) % 500 == 0:
                handle.flush()
                print('NOISE_FILTER_PROGRESS', i + 1, '/', len(pending), flush=True)
    if len(previous) != len(rows) or len({r['path'] for r in previous}) != len(rows):
        raise ValueError('Noise audit coverage mismatch')
    summaries = []
    for source in ('dns_noise', 'demand_48k', 'esc50'):
        records = [x for x in previous if x['source'] == source]
        kept = [x for x in records if x['kept']]
        manifest = args.out / f'{source}.json'
        hours = math.fsum(x['duration_seconds'] for x in kept) / 3600
        manifest.write_text(json.dumps(dict(name=source, root=str(DATA), num_files=len(kept),
            duration_hours=hours, files=[str(Path(x['path']).relative_to(DATA)) for x in kept]), indent=2) + '\n')
        summaries.append(dict(name=source, input_files=len(records), retained_files=len(kept), hours=hours,
            input_hours=math.fsum(x['duration_seconds'] for x in records) / 3600,
            label_excluded_hours=math.fsum(x['duration_seconds'] for x in records if x['vad'].startswith('not_needed')) / 3600,
            vad_excluded_hours=math.fsum(x['duration_seconds'] for x in records if x['vad'] == 'silero_onnx_cpu' and not x['kept']) / 3600,
            label_excluded=sum(bool(x['reasons']) and x['vad'].startswith('not_needed') for x in records),
            vad_excluded=sum(x['vad'] == 'silero_onnx_cpu' and not x['kept'] for x in records),
            filelist=str(manifest), retained_categories=dict(Counter(label for x in kept for label in x['labels'])),
            retained_category_hours={label: math.fsum(x['duration_seconds'] for x in kept if label in x['labels']) / 3600
                for label in sorted({label for x in kept for label in x['labels']})}))
    summary = dict(sources=summaries, complete=not args.skip_esc50, quality_filter='none; no DNSMOS for noise',
        label_roots=HUMAN_ROOTS, esc_vocal_categories=sorted(ESC_VOCAL),
        demand_excluded_scenes=sorted(DEMAND_HUMAN_SCENES),
        vad_rule='Silero ONNX: peak normalize 0.95; p>=0.5 for >=256 ms; whole clip excluded',
        vad_model_sha256=hashlib.sha256((LABELS / 'silero_vad.onnx').read_bytes()).hexdigest(),
        total_hours=math.fsum(x['hours'] for x in summaries),
        limitation='Automatic labels and speech detection cannot certify absence of every faint/unlabelled vocal event.')
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('NOISE_FILTER_COMPLETE', [(s['name'], s['retained_files'], s['hours']) for s in summaries], flush=True)


if __name__ == '__main__':
    main()
