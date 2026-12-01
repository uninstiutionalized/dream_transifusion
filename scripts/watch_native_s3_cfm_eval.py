#!/usr/bin/env python3
"""Evaluate a completed standalone Native → S3 → CFM URGENT run."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import time

from watch_urgent_single_eval import read, save, ready, submit, job_status, collect
from score_urgent_aligned_tokens import score as score_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    out = Path(plan['output'])
    lock = (out / 'evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = out / 'evaluation_state.json'
    state = read(state_path) if state_path.exists() else {'jobs': {}, 'started_at': time.time()}
    if any('job_id' not in job for job in state['jobs'].values()):
        raise RuntimeError('Unresolved submission; inspect state before restarting')
    next_status = 0
    try:
        while True:
            metadata = out / 'inference_meta.json'
            inference = read(metadata) if metadata.exists() else {}
            if inference.get('status') == 'error':
                raise RuntimeError(f"Inference failed: {inference.get('error')}")
            complete = inference.get('status') == 'complete' and ready(plan)
            state['status'] = 'evaluating' if complete else 'waiting_for_inference'
            if complete:
                if (inference.get('semantic_source') != 'native_predicted_s3'
                        or inference.get('clean_reference_used')
                        or inference.get('native_checkpoint') != plan['native_checkpoint']):
                    raise ValueError('Unexpected Native semantic source')
                if 'token_accuracy' not in state:
                    gt = Path(plan['workdir']) / 'runs/inference_urgent26_aligned10s_gt_s3_60k_20261115'
                    try:
                        token_result = score_tokens(out, gt)
                        save(out / 'token_accuracy_aligned.json', token_result)
                        state['token_accuracy'] = token_result['token_accuracy']
                    except ValueError as exc:
                        # Never silently compare unequal windows or truncate tokens.
                        state['token_accuracy'] = {'error': str(exc)}
                submit(plan, state, state_path, 'quality')
                if not state.get('quality_path_verified'):
                    response = subprocess.run(
                        ['vc', 'logs', '--task', state['jobs']['quality']['job_id']+'-master-0',
                         '--lines', '80'], text=True, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, timeout=60)
                    (out / 'quality_task.log').write_text(response.stdout)
                    state['quality_path_verified'] = response.returncode == 0 and '[DNSMOS]' in response.stdout
                if state.get('quality_path_verified'):
                    submit(plan, state, state_path, 'asr')
                result = collect(plan)
                if result:
                    result.update(native_checkpoint=plan['native_checkpoint'],
                                  inference_job=plan['inference_job'], jobs=state['jobs'])
                    save(out / 'metrics_summary.json', result)
                    # Structured W&B-importable evaluation metrics; inference has
                    # its own offline W&B run. Keep all source metric files too.
                    save(out / 'wandb_evaluation_metrics.json', {
                        'project': 'dream-gsr', 'name': out.name+'-evaluation',
                        'config': plan, 'summary': {'eval/'+k: v for k, v in result['scores'].items()},
                        'token_accuracy': state.get('token_accuracy'),
                    })
                    state.update(status='complete', updated_at=time.time())
                    save(state_path, state)
                    print('NATIVE_S3_CFM_ALL_METRICS_COMPLETE', result['scores'], flush=True)
                    return
            if time.time() >= next_status:
                state['inference_status'] = job_status(plan['inference_job'], out)
                if state['inference_status'] == 'Completed' and not complete:
                    raise RuntimeError('Inference completed without validated outputs')
                for job in state['jobs'].values():
                    job['status'] = job_status(job['job_id'], out)
                next_status = time.time() + 180
            state['updated_at'] = time.time()
            save(state_path, state)
            print(state['status'], state.get('inference_status'), flush=True)
            time.sleep(30)
    except Exception as exc:
        state.update(status='error', error=repr(exc), updated_at=time.time())
        save(state_path, state)
        raise


if __name__ == '__main__':
    main()
