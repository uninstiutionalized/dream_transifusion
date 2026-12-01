#!/usr/bin/env python3
"""Run the existing comparable URGENT quality/ASR scorers in local Docker."""
import argparse
import fcntl
from pathlib import Path
import shlex
import subprocess
import time

from watch_urgent_single_eval import collect, read, ready, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--quality-device', type=int, required=True)
    parser.add_argument('--asr-device', type=int, required=True)
    args = parser.parse_args()
    if args.quality_device == args.asr_device:
        parser.error('Use distinct free physical NPUs for quality and ASR')
    plan = read(args.plan)
    out = Path(plan['output'])
    lock = (out / 'evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not ready(plan):
        raise RuntimeError('Inference outputs are incomplete')
    state_path = out / 'evaluation_state.json'
    previous = read(state_path) if state_path.exists() else {}
    state = dict(status='evaluating', runtime='local_docker', jobs={},
                 previous_jobs=previous.get('jobs', {}), started_at=time.time(),
                 inference_status='complete', inference_job=plan['inference_job'])
    token_path = out / 'token_accuracy_aligned.json'
    if token_path.exists():
        state['token_accuracy'] = read(token_path)['token_accuracy']
    record = dict(project='dream-gsr', name=out.name+'-local-evaluation', config=plan,
                  summary={}, status='running', token_accuracy=state.get('token_accuracy'))
    save(out / 'wandb_evaluation_metrics.json', record)
    processes = {}
    handles = []
    try:
        for key, device, script in (
            ('quality', args.quality_device, 'run_urgent_quality_single_npu.sh'),
            ('asr', args.asr_device, 'run_urgent_asr_4npu.sh'),
        ):
            name = f'cgy_native150k_urgent_{key}_{int(state["started_at"])}'
            command = 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && bash scripts/'
            command += script + ' ' + shlex.quote(plan['output'])
            cmd = ['docker', 'run', '--rm', '--name', name, '--runtime=ascend',
                   '--shm-size=16g', '-e', f'ASCEND_VISIBLE_DEVICES={device}',
                   '-e', 'ASR_DEVICE_LIST=0', '-e', 'OMP_NUM_THREADS=4',
                   '-e', 'MKL_NUM_THREADS=4', '-e', 'OPENBLAS_NUM_THREADS=4',
                   '-e', 'PYTHONUNBUFFERED=1',
                   '-v', plan['home']+':'+plan['home'], '-w', plan['workdir'],
                   plan[key+'_image'], 'bash', '-c', command]
            log = out / f'local_{key}.log'
            state['jobs'][key] = dict(status='launching', command=cmd,
                container_name=name, physical_device=device, npu=1,
                parent_job=plan['inference_job'], log=str(log))
            save(state_path, state)
            handle = log.open('a')
            handles.append(handle)
            process = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT)
            processes[key] = process
            state['jobs'][key].update(status='running', pid=process.pid)
            save(state_path, state)
        while True:
            for key, process in processes.items():
                code = process.poll()
                if code is not None:
                    state['jobs'][key].update(status='complete' if code == 0 else 'error',
                                              exit_code=code)
            state['updated_at'] = time.time()
            save(state_path, state)
            # Let the independent scorer finish even if its peer fails.
            if all(p.poll() is not None for p in processes.values()):
                if any(p.returncode for p in processes.values()):
                    raise RuntimeError('A local scorer failed; inspect local_quality/asr.log')
                result = collect(plan)
                if result is None:
                    raise RuntimeError('Scorers exited without complete metrics')
                result.update(native_checkpoint=plan.get('native_checkpoint'),
                              inference_job=plan['inference_job'], jobs=state['jobs'])
                save(out / 'metrics_summary.json', result)
                record.update(status='complete', summary={'eval/'+k:v for k,v in result['scores'].items()})
                state['status'] = 'complete'
                print('LOCAL_URGENT_METRICS_COMPLETE', result['scores'], flush=True)
                break
            time.sleep(30)
    except Exception as exc:
        state.update(status='error', error=repr(exc))
        record.update(status='error', error=repr(exc))
        raise
    finally:
        save(state_path, state)
        save(out / 'wandb_evaluation_metrics.json', record)
        for handle in handles:
            handle.close()


if __name__ == '__main__':
    main()
