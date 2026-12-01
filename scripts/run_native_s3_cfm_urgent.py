#!/usr/bin/env python3
"""Run the standalone Native S3 predictor and teacher-forced SenSE CFM."""
import argparse
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    out = Path(plan['output'])
    out.mkdir(parents=True, exist_ok=True)
    expected = {p.stem for p in Path(plan['input']).glob('fileid_*.flac')}
    if len(expected) != plan['expected']:
        raise ValueError('Unexpected URGENT input count')
    config = json.loads((Path(plan['run_dir']) / 'config.json').read_text())
    if config['model_arch'] != 'native_audio_dlm' or config['audio_codebook_size'] != 4096:
        raise ValueError('Expected standalone Native S3 model')
    if not config['variable_length'] or config['seconds'] != 10:
        raise ValueError('Expected 10-second variable-length Native training')
    import wandb
    run = wandb.init(project='dream-gsr', name=out.name, job_type='inference',
                     mode='offline', dir=str(out), config=plan)
    started = time.monotonic()
    processes = []
    handles = []
    meta = {**plan, 'status': 'running', 'hostname': socket.gethostname(),
            'semantic_source': 'native_predicted_s3', 'clean_reference_used': False,
            'wandb_run_id': run.id}

    def save_meta():
        temporary = out / 'inference_meta.tmp'
        temporary.write_text(json.dumps(meta, indent=2) + '\n')
        temporary.replace(out / 'inference_meta.json')

    save_meta()
    try:
        with tempfile.TemporaryDirectory(prefix='native-s3-cfm-') as local:
            native = Path(local) / 'native.pt'
            cfm = Path(local) / 'cfm.pt'
            shutil.copyfile(plan['native_checkpoint'], native)
            shutil.copyfile(plan['checkpoint'], cfm)
            for rank in range(plan['num_shards']):
                shard = out / f'shard{rank}'
                command = [sys.executable, '-u', 'scripts/infer_batch.py',
                           '--run-dir', plan['run_dir'], '--checkpoint', str(native),
                           '--sense-fm-ckpt', str(cfm), '--sense-fm-variant', 'standard',
                           '--input-dir', plan['input'], '--output-dir', str(shard),
                           '--steps', str(plan['semantic_steps']),
                           '--sense-nfe-step', str(plan['steps']),
                           '--sense-cfg-strength', str(plan['cfg_strength']),
                           '--sense-cfg-null-mode', 'token_and_noisy', '--sense-seed', '0',
                           '--chunk-seconds', str(plan['chunk_seconds']),
                           '--overlap-seconds', str(plan['overlap_seconds']),
                           '--chunk-batch-size', '1', '--file-batch-size', '1',
                           '--temperature', '0', '--decode-strategy', 'legacy',
                           '--device', f'npu:{rank}', '--num-shards', str(plan['num_shards']),
                           '--shard-index', str(rank)]
                handle = (out / f'shard{rank}.log').open('w')
                handles.append(handle)
                processes.append(subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in processes):
                bad = [p.returncode for p in processes if p.poll() not in (None, 0)]
                if bad:
                    raise RuntimeError(f'Inference worker failed: {bad}; inspect shard logs')
                time.sleep(5)
            if any(p.returncode for p in processes):
                raise RuntimeError('Inference worker failed; inspect shard logs')
        summaries = [json.loads(p.read_text()) for p in sorted(out.glob('shard*/summary.json'))]
        if len(summaries) != plan['num_shards'] or any(s['failed'] for s in summaries):
            raise ValueError('Incomplete shard summaries')
        if any(s['checkpoint_step'] != 150000 or s['steps'] != 2 or
               s['chunk_seconds'] != 10 or s['overlap_seconds'] != 1 for s in summaries):
            raise ValueError('Unexpected resolved Native inference settings')
        waves = list(out.glob('shard*/fileid_*.wav'))
        if len(waves) != len(expected) or {p.stem for p in waves} != expected:
            raise ValueError('Incomplete or duplicate generated files')
        for wave in waves:
            (out / wave.name).symlink_to(wave.relative_to(out))
        with (out / 'manifest.jsonl').open('w') as manifest:
            for path in sorted(out.glob('shard*/manifest.jsonl')):
                manifest.write(path.read_text())
        rows = [json.loads(line) for line in (out / 'manifest.jsonl').read_text().splitlines()]
        elapsed = time.monotonic() - started
        metrics = {'inference/processed': len(waves), 'inference/failed': 0,
                   'inference/wall_seconds': elapsed,
                   'inference/audio_seconds': sum(r['audio_duration_sec'] for r in rows)}
        run.log(metrics)
        meta.update(status='complete', processed=len(waves), failed=0, metrics=metrics)
        save_meta()
        print('NATIVE_S3_CFM_INFERENCE_COMPLETE', json.dumps(metrics), flush=True)
    except BaseException as exc:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        meta.update(status='error', error=repr(exc))
        save_meta()
        run.finish(exit_code=1)
        raise
    finally:
        for handle in handles:
            handle.close()
    run.finish()


if __name__ == '__main__':
    main()
