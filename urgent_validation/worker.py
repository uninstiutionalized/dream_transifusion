"""Local Docker validation worker. One NPU per worker, no VC submissions."""
from __future__ import annotations

import argparse
import csv
from collections import deque
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time

from .dataset import materialize
from .queue import ROOT, absolute, atomic_json, read, settings

HOST_HOME = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu')


def run_label(spec):
    run = Path(spec['training_dir'])
    return run.parent.name if run.name in ('stage1', 'stage2') else run.name


def metric_rows(path, ids):
    with Path(path).open() as handle:
        rows = [r for r in csv.DictReader(handle) if r['filename'] != 'Average']
    actual = [Path(r['filename']).stem for r in rows]
    if len(actual) != len(ids) or set(actual) != set(ids):
        raise ValueError(f'Missing/duplicate/unexpected metric IDs in {path}')
    return rows


def collect(spec):
    out = Path(spec['output'])
    rows = read(spec['policy']['dataset'])['rows']
    if spec.get('diagnostic_limit'):
        rows = rows[:spec['diagnostic_limit']]
    ids = [r['id'] for r in rows]
    scores = {}
    for filename, columns in [('_dnsmos.csv', {'SIG':'DNSMOS_SIG', 'BAK':'DNSMOS_BAK',
        'OVRL':'DNSMOS_OVRL', 'P808_MOS':'DNSMOS_P808'}),
        ('_nisqa.csv', {k:k for k in ['NISQA_MOS', 'NISQA_NOISINESS', 'NISQA_DISCONTINUITY',
                                     'NISQA_COLORATION', 'NISQA_LOUDNESS']})]:
        values = metric_rows(out/'metrics'/filename, ids)
        for key, name in columns.items():
            numbers = [float(r[key]) for r in values]
            if not all(math.isfinite(x) for x in numbers):
                raise ValueError(f'Nonfinite {key}')
            scores[name] = sum(numbers)/len(numbers)
    asr_dir = out/'metrics/urgent2026'
    transcripts = [json.loads(line) for line in (asr_dir/'transcripts.jsonl').read_text().splitlines()]
    if len(transcripts) != len(ids) or {r['utt_id'] for r in transcripts} != set(ids):
        raise ValueError('ASR transcript ID mismatch')
    asr = read(asr_dir/'urgent2026_metrics.json')
    if asr['num_utterances'] != len(ids):
        raise ValueError('Incomplete ASR scoring')
    for key in ('CAcc', 'WER', 'CER'):
        scores[key] = float(asr[key])
    if not all(math.isfinite(x) for x in scores.values()):
        raise ValueError('Nonfinite aggregate')
    return dict(update=spec['update'], checkpoint=spec['checkpoint'], count=len(ids), scores=scores,
                dataset_sha256=spec['dataset_sha256'], family=spec['family'],
                protocol=read(out/'inference_protocol.json'), diagnostic=bool(spec.get('diagnostic_limit')))


def publish(spec):
    result = collect(spec)
    out = Path(spec['output'])
    atomic_json(out/'metrics_summary.json', result)
    prefix = 'diagnostic_urgent200' if result['diagnostic'] else 'valid_urgent200'
    scalars = {prefix+'/'+k: value for k, value in result['scores'].items()}
    training = Path(spec['training_dir'])
    training_log = training/('metrics.jsonl' if spec['family'] == 'cfm' else 'train_rank0.jsonl')
    window = deque(maxlen=500)
    if training_log.exists():
        with training_log.open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # The active trainer may have a partial last line.
                if spec['update']-500 < row.get('update', 0) <= spec['update']:
                    window.append(row)
        for tag, aliases in {'fm_loss': ('fm_loss', 'loss'),
                             'fm_conditioned': ('fm_gt', 'fm_loss_conditional'),
                             'semantic_ce': ('semantic_loss',)}.items():
            values = [next((r[k] for k in aliases if k in r), None) for r in window]
            values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
            if values and (tag != 'semantic_ce' or any(values)):
                scalars['train_window500/'+tag] = sum(values)/len(values)
        if window:
            hours = window[-1].get('audio_hours', window[-1].get('consumed_audio_hours'))
            if hours is not None:
                scalars['exposure/audio_hours'] = hours
    result['training_window_scalars'] = {k:v for k,v in scalars.items() if not k.startswith(prefix+'/')}
    atomic_json(out/'metrics_summary.json', result)
    from torch.utils.tensorboard import SummaryWriter
    # The caller never mutates the active training W&B run at a past step.
    # An importable record and separate TensorBoard event stream use checkpoint step.
    tb = out/'tensorboard' if result['diagnostic'] else Path(spec['training_dir'])/'tensorboard'
    with SummaryWriter(str(tb), filename_suffix='.urgent200') as writer:
        for key, value in scalars.items():
            writer.add_scalar(key, value, spec['update'])
        writer.add_text(prefix+'/protocol', json.dumps(result['protocol'], ensure_ascii=False), spec['update'])
    atomic_json(out/'wandb_evaluation_metrics.json', dict(project='dream-gsr',
        name=run_label(spec)+f'-urgent200-{spec["update"]}',
        status='complete', step=spec['update'], config=spec, summary=scalars))
    # A common logdir also overlays stage1/stage2 on the same accumulated update axis.
    shared = ROOT/'runs/urgent200_validation/tensorboard'/run_label(spec)
    if not result['diagnostic']:
        with SummaryWriter(str(shared), filename_suffix=f'.{spec["id"]}') as writer:
            for key, value in scalars.items():
                writer.add_scalar(key, value, spec['update'])
    print('URGENT200_METRICS '+json.dumps(result, ensure_ascii=False), flush=True)


def verify_audio(spec):
    import soundfile as sf
    import numpy as np
    rows = read(spec['policy']['dataset'])['rows']
    if spec.get('diagnostic_limit'):
        rows = rows[:spec['diagnostic_limit']]
    directory = Path(spec['output'])/'audio'
    paths = list(directory.glob('fileid_*.wav'))
    if len(paths) != len(rows) or {p.stem for p in paths} != {r['id'] for r in rows}:
        raise ValueError('Incomplete inference audio IDs')
    for row in rows:
        wave, sr = sf.read(directory/(row['id']+'.wav'), dtype='float32')
        if not np.isfinite(wave).all() or abs(len(wave)/sr-row['duration']) > .01:
            raise ValueError(f'Invalid enhanced audio {row["id"]}')


def docker(spec, device, stage, image, command, *, env=None, extra_mount=None):
    out = Path(spec['output'])
    name = f'cgy-urgent200-{spec["id"]}-{stage}'
    argv = ['docker', 'run', '--rm', '--name', name, '--runtime=ascend', '--shm-size=16g',
            '-e', f'ASCEND_VISIBLE_DEVICES={device}', '-v', f'{HOST_HOME}:{HOST_HOME}', '-w', str(ROOT)]
    environment = dict(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                       PYTHONUNBUFFERED='1', WANDB_MODE='offline',
                       WANDB_PROJECT='dream-gsr',
                       WANDB_RUN_NAME=run_label(spec)+f'-urgent200-{spec["update"]}-{stage}',
                       DNSMOS_BACKEND='onnx', DNSMOS_FORCE_CPU='1',
                       DNSMOS_ORT_INTRA_THREADS='1', DNSMOS_ORT_INTER_THREADS='1',
                       **(env or {}))
    for key, value in environment.items():
        argv += ['-e', f'{key}={value}']
    if extra_mount:
        argv += ['-v', f'{extra_mount}:{extra_mount}']
    # This HPC's docker wrapper can return 0 after printing a container error.
    # Require an in-container success marker, never infer success from host rc alone.
    marker = out/f'.{stage}_success'
    marker.unlink(missing_ok=True)
    shell = ('source /usr/local/Ascend/ascend-toolkit/set_env.sh && '+shlex.join(command)
             +' && touch '+shlex.quote(str(marker)))
    argv += [image, 'bash', '-c', shell]
    atomic_json(out/(stage+'_command.json'), dict(command=argv, physical_device=device,
                parent_request=spec['id'], parent_job=spec.get('parent_job'), container_name=name))
    with (out/(stage+'.log')).open('a') as log:
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not marker.is_file():
        raise RuntimeError(f'Container stage {stage} did not succeed; inspect {out / (stage+".log")}')


def run(request, device, *, retry_failed=False):
    spec = read(request)
    if spec.get('cancelled'):
        return
    out = Path(spec['output'])
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'worker.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return
    state_path = out/'state.json'
    previous = read(state_path) if state_path.exists() else {}
    if previous.get('status') in ('complete', 'running') or (previous.get('status') == 'failed' and not retry_failed):
        lock.close()
        return
    state = dict(status='running', started_at=time.time(), host=socket.gethostname(),
                 device=device, worker_pid=os.getpid(), request=str(request), step=spec['update'])
    atomic_json(state_path, state)
    try:
        p = spec['policy']
        if hashlib.sha256(Path(p['dataset']).read_bytes()).hexdigest() != spec['dataset_sha256']:
            raise ValueError('The frozen validation dataset changed')
        dataset = read(p['dataset'])
        if spec.get('diagnostic_limit'):
            dataset = {**dataset, 'rows': dataset['rows'][:spec['diagnostic_limit']]}
        inputs = materialize(dataset, out/'inputs')
        try:
            verify_audio(spec)
            audio_complete = True
        except (ValueError, FileNotFoundError):
            audio_complete = False
        if not audio_complete:
            # Local staging avoids concurrent reads of large torch zip files from NFS.
            with tempfile.TemporaryDirectory(prefix='urgent200-') as temp:
                checkpoint = Path(temp)/'model.pt'
                before = Path(spec['checkpoint']).stat()
                shutil.copyfile(spec['checkpoint'], checkpoint)
                after = Path(spec['checkpoint']).stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise RuntimeError('Checkpoint changed while staging; refusing mixed weights')
                atomic_json(out/'checkpoint_identity.json', dict(path=spec['checkpoint'],
                    size=after.st_size, mtime_ns=after.st_mtime_ns, update=spec['update']))
                state['stage'] = 'inference'
                atomic_json(state_path, state)
                docker(spec, device, 'inference', p['inference_image'],
                    ['python', '-m', 'urgent_validation.infer', '--request', str(request),
                     '--checkpoint', str(checkpoint)], extra_mount=temp)
        verify_audio(spec)
        metrics = out/'metrics'
        metrics.mkdir(exist_ok=True)
        state['stage'] = 'quality'
        atomic_json(state_path, state)
        for stage, command in [
            ('dnsmos', ['python', '-m', 'evaluation.dnsmos', '--testset_dir', str(out/'audio'),
                        '--csv_path', str(metrics/'_dnsmos.csv'), '--workers', '8']),
            ('nisqa', ['python', '-m', 'evaluation.nisqa', '--testset-dir', str(out/'audio'),
                       '--device', 'npu:0', '--output-dir', str(metrics), '--batch-size', '8', '--num-workers', '0'])]:
            try:
                metric_rows(metrics/f'_{stage}.csv', [r['id'] for r in dataset['rows']])
            except (FileNotFoundError, ValueError, KeyError):
                docker(spec, device, stage, p['quality_image'], command)
        state['stage'] = 'asr'
        atomic_json(state_path, state)
        docker(spec, device, 'asr', p['asr_image'], ['bash', 'scripts/run_urgent_asr_4npu.sh',
            str(out/'audio'), str(metrics)], env=dict(ASR_DEVICE_LIST='0',
            URGENT_DATA_DIR=str(inputs/'asr'), EXPECTED=str(len(dataset['rows'])),
            ASR_BEAM_SIZE=str(p['asr_beam_size'])))
        state['stage'] = 'publish'
        atomic_json(state_path, state)
        docker(spec, device, 'publish', p['quality_image'],
            ['python', '-m', 'urgent_validation.worker', '--publish', str(request)],
            env={'PYTHONPATH': str(ROOT/'runs/urgent200_validation/logging_dependencies')})
        state.update(status='complete', finished_at=time.time())
    except Exception as exc:
        state.update(status='failed', error=repr(exc), finished_at=time.time())
        print(f'URGENT200_FAILED {request}: {exc}', flush=True)
    finally:
        atomic_json(state_path, state)
        lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', type=int)
    p.add_argument('--once', action='store_true')
    p.add_argument('--request', type=Path)
    p.add_argument('--publish', type=Path)
    p.add_argument('--retry-failed', action='store_true', help='Retry one explicitly selected failed request')
    args = p.parse_args()
    if args.publish:
        publish(read(args.publish))
        return
    if args.device is None:
        p.error('--device is required')
    if args.retry_failed and not args.request:
        p.error('--retry-failed requires --request; no unbounded automatic retry')
    device_lock = open(f'/tmp/dream-gsr-urgent200-npu{args.device}.lock', 'a')
    fcntl.flock(device_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue = absolute(settings()['queue_dir'])
    while True:
        paths = [args.request] if args.request else sorted(queue.glob('*.json'), key=lambda p: p.stat().st_mtime_ns)
        for request in paths:
            run(request, args.device, retry_failed=args.retry_failed)
        if args.once or args.request:
            break
        time.sleep(20)


if __name__ == '__main__':
    main()
