"""Publish portable, sparse training curves with completed URGENT200 scores.

Read source logs only. Keep real training values every 100 updates, first/last
points and stage boundaries; retain every completed validation checkpoint.
Never fabricate scores for checkpoints that have not finished evaluation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from compare_20k40k_training import ROOT, read_training
from import_20k40k_wandb_scalars import metric_values


RUNS = [
    dict(name='S3_clean_8NPU', directory='cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111',
         semantic_loss=False, note='Clean GT S3 condition; 8 NPU x 76800 frames; 20k+40k.'),
    dict(name='LongCat_clean_8NPU', directory='cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111',
         semantic_loss=False, note='Clean GT LongCat condition; 8 NPU x 76800 frames; 20k+40k.'),
    dict(name='LongCat_noisy_4NPU', directory='cfm_emilia_longcat_noisy_official_22x1024_10s_40k80k_4npu_20261112',
         semantic_loss=False, note='Noisy LongCat condition; 4 NPU x 76800 frames; 40k+80k. Steps are not rescaled.'),
    dict(name='Native_DLM_CFM', directory='native_latent_cfm_joint_20k40k', semantic_loss=True,
         note='Historical 8 NPU x 38400 frames run; 20k+40k. Half the canonical padded-frame budget.'),
    dict(name='CTC_noisy_CFM_canonical', directory='ctc_latent_cfm_20k40k_canonical_20261125',
         semantic_loss=False, note='Frozen noisy-speech CTC condition; canonical 8 NPU x 76800 frames; 20k+40k.'),
    dict(name='CTC_clean_CFM', directory='ctc_clean_latent_cfm_20k40k_8npu_20261202_tb100',
         semantic_loss=False, note='Frozen clean-speech CTC condition + noisy Mel; 8 NPU x 76800 frames; live snapshot.'),
    dict(name='G2P_prefixpad_CFM', directory='g2p_prefixpad_20k40k_8npu_20261203',
         semantic_loss=False, note='Clean-transcript phonemes + noisy Mel; complete <=10s training utterances; 8 NPU x 76800 frames; live snapshot.'),
]


def portable(value):
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v) for v in value]
    if isinstance(value, str) and value.startswith(str(ROOT)+'/'):
        return str(Path(value).relative_to(ROOT))
    return value


def completed_validation(directory, last_update, dataset_hash):
    paths = sorted(directory.glob('validation_urgent200/update_*/metrics_summary.json'))
    paths += sorted(directory.glob('stage[12]/validation_urgent200/update_*/metrics_summary.json'))
    results, skipped = {}, []
    for path in paths:
        state_path = path.with_name('state.json')
        state = json.loads(state_path.read_text()) if state_path.is_file() else {}
        if state.get('status') != 'complete' or state.get('cancelled'):
            skipped.append(str(path))
            continue
        raw = path.read_bytes()
        result = json.loads(raw)
        if result['diagnostic'] or result['count'] != 200 or result['dataset_sha256'] != dataset_hash:
            raise ValueError(f'Not a completed canonical URGENT200 evaluation: {path}')
        step = int(result['update'])
        if step > last_update or step <= 0 or step % 10000 or step in results:
            raise ValueError(f'Duplicate or inconsistent validation update: {path}')
        required = {'CAcc', 'WER', 'CER', 'DNSMOS_SIG', 'DNSMOS_BAK', 'DNSMOS_OVRL', 'DNSMOS_P808', 'NISQA_MOS'}
        if not required <= result['scores'].keys() or not all(math.isfinite(v) for v in result['scores'].values()):
            raise ValueError(f'Missing/nonfinite validation metrics: {path}')
        results[step] = dict(result, source=str(path), source_sha256=hashlib.sha256(raw).hexdigest())
    return [results[s] for s in sorted(results)], skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--every', type=int, default=100)
    args = parser.parse_args()
    if args.every < 1:
        raise ValueError('--every must be positive')
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tensorboard.compat.proto import event_pb2, summary_pb2
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f'Use a new snapshot directory: {out}')
    dataset = ROOT/'configs/evaluation/urgent200_manifest.json'
    dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
    manifest = dict(snapshot_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        source_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT)),
        training_sampling=dict(every_updates=args.every, aggregation='none; original values at selected steps',
                               retain='first, last, stage boundaries, and multiples of every_updates'),
        validation='All completed URGENT200 checkpoints; no interpolation; CAcc is ASR character accuracy, not token accuracy.',
        dataset=str(dataset.relative_to(ROOT)), dataset_sha256=dataset_hash,
        wall_time='export time; compare the Step axis', runs=[])
    with tempfile.TemporaryDirectory(prefix='g2p-tensorboard-export-') as scratch:
        staging = Path(scratch)
        for spec in RUNS:
            rows, provenance = read_training(spec)
            keep = {rows[0]['update'], rows[-1]['update']}
            for previous, row in zip(rows, rows[1:]):
                if previous['stage'] != row['stage']:
                    keep.update((previous['update'], row['update']))
            sampled = [row for row in rows if row['update'] in keep or row['update'] % args.every == 0]
            validation, skipped = completed_validation(ROOT/'runs'/spec['directory'], rows[-1]['update'], dataset_hash)
            events = {row['update']: metric_values(row) for row in sampled}
            for result in validation:
                values = events.setdefault(result['update'], {})
                values.update({'valid_urgent200/'+key: value for key, value in result['scores'].items()})
                values.update(result.get('training_window_scalars', {}))
            local = staging/'tensorboard'/spec['name']
            writer = EventFileWriter(str(local))
            for step, values in sorted(events.items()):
                summary = summary_pb2.Summary(value=[summary_pb2.Summary.Value(tag=tag, simple_value=value)
                    for tag, value in sorted(values.items())])
                writer.add_event(event_pb2.Event(wall_time=time.time(), step=step, summary=summary))
            writer.close()
            # Read every scalar back with the same reader used by TensorBoard.
            reader = EventAccumulator(str(local), size_guidance={'scalars': 0}).Reload()
            expected = {}
            for step, values in sorted(events.items()):
                for tag, value in values.items():
                    expected.setdefault(tag, []).append((step, value))
            assert set(reader.Tags()['scalars']) == set(expected)
            for tag, pairs in expected.items():
                actual = reader.Scalars(tag)
                assert len(actual) == len(pairs), (spec['name'], tag)
                assert all(a.step == step and math.isclose(a.value, value, rel_tol=1e-6, abs_tol=1e-10)
                           for a, (step, value) in zip(actual, pairs)), (spec['name'], tag)
            metadata = dict(**spec, source=provenance, training_rows=len(rows), training_points=len(sampled),
                last_training_update=rows[-1]['update'], validation_updates=[v['update'] for v in validation],
                validation_status='complete checkpoints listed' if validation else 'no completed checkpoint yet',
                skipped_incomplete_summaries=skipped, verified_scalar_points=sum(map(len, expected.values())),
                tags=sorted(expected))
            manifest['runs'].append(portable(metadata))
            (local/'validation.json').write_text(json.dumps(portable(validation), ensure_ascii=False, indent=2)+'\n')
            print(f"COMPACT_VERIFIED {spec['name']} train={len(sampled)} last={rows[-1]['update']} validation={len(validation)}", flush=True)
        manifest['files'] = {str(path.relative_to(staging)): dict(bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sorted(staging.rglob('*')) if path.is_file()}
        (staging/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
        shutil.copytree(staging, out)
    print('COMPACT_SNAPSHOT_READY', out, flush=True)


if __name__ == '__main__':
    main()
