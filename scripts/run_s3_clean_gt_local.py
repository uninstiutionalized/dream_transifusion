#!/usr/bin/env python3
"""Run fresh S3 oracle inference and all comparable URGENT scorers locally.

One free physical NPU is reused sequentially, keeping other local jobs intact.
Container IDs and commands are persisted so the controller can be resumed.
"""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import time

from watch_urgent_single_eval import collect, read, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    out = Path(plan['output'])
    lock = (out / 'evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert plan['runtime'] == 'local_docker'
    assert plan['inference_npu'] == plan['quality_npu'] == plan['asr_npu'] == 1
    state_path = out / 'local_pipeline_state.json'
    state = read(state_path) if state_path.exists() else dict(
        status='starting', runtime='local_docker', phases={}, started_at=time.time())
    if state['status'] == 'complete':
        print('LOCAL_PIPELINE_ALREADY_COMPLETE', flush=True)
        return
    wandb = dict(project='dream-gsr', name=out.name+'-evaluation', config=plan,
                 status='waiting_for_inference', summary={})

    def persist():
        state['updated_at'] = time.time()
        save(state_path, state)
        save(out / 'evaluation_state.json', state)

    def inspect(container):
        result = subprocess.run(['docker', 'inspect', '--format', '{{json .State}}', container],
            capture_output=True, text=True, timeout=30, check=True)
        return json.loads(result.stdout)

    def run_phase(phase, script):
        state['status'] = phase
        persist()
        if phase not in state['phases']:
            name = plan['container_prefix'] + '-' + phase
            command = 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && '
            command += shlex.join(['bash', 'scripts/'+script, plan['output']]
                                 + (['1'] if phase == 'inference' else []))
            cmd = ['docker', 'run', '-d', '--name', name, '--runtime=ascend',
                   '--shm-size=16g', '-e', f"ASCEND_VISIBLE_DEVICES={plan['physical_npu']}",
                   '-e', 'ASR_DEVICE_LIST=0', '-e', 'OMP_NUM_THREADS=4',
                   '-e', 'MKL_NUM_THREADS=4', '-e', 'OPENBLAS_NUM_THREADS=4',
                   '-e', 'PYTHONUNBUFFERED=1',
                   '-v', plan['home']+':'+plan['home'], '-w', plan['workdir'],
                   plan[phase+'_image'], 'bash', '-c', command]
            item = dict(status='launching', container_name=name, command=cmd,
                        physical_npu=plan['physical_npu'], npu=1, started_at=time.time())
            state['phases'][phase] = item
            persist()
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            (out / f'local_{phase}_launch.log').write_text(result.stdout+result.stderr)
            if result.returncode:
                raise RuntimeError(f'Inspect {phase} container launch; no automatic resubmission')
            item.update(container_id=result.stdout.strip().splitlines()[-1], status='running')
            persist()
        item = state['phases'][phase]
        if 'container_id' not in item:
            raise RuntimeError(f'Inspect ambiguous {phase} launch before resuming')
        if phase == 'inference':
            plan['inference_job'] = item['container_id']
            save(args.plan, plan)
        else:
            item['parent_inference_container'] = plan['inference_job']
        print('LOCAL_PHASE', phase, item['container_id'], flush=True)
        while True:
            current = inspect(item['container_id'])
            item.update(container_status=current['Status'])
            persist()
            if not current['Running']:
                logs = subprocess.run(['docker', 'logs', item['container_id']],
                    capture_output=True, text=True, timeout=60)
                (out / f'local_{phase}.log').write_text(logs.stdout+logs.stderr)
                item.update(exit_code=current['ExitCode'], finished_at=time.time())
                if current['ExitCode']:
                    item['status'] = 'error'
                    raise RuntimeError(f'{phase} failed: see local_{phase}.log and shard/scorer logs')
                item['status'] = 'complete'
                persist()
                return
            time.sleep(15)

    try:
        save(out/'wandb_evaluation_metrics.json', wandb)
        run_phase('inference', 'run_s3_cfm60k_clean_gt_2npu.sh')
        meta = read(out/'inference_meta.json')
        assert meta['status'] == 'complete' and meta['processed'] == plan['expected']
        for key in ('checkpoint', 'cfm_config', 'cfg_strength', 'cfg_null_mode',
                    'cfm_seed', 'noisy_normalization', 'match_rms', 'output_peak_guard'):
            assert meta[key] == plan[key], key
        assert meta['cfm_nfe'] == plan['cfm_steps']
        assert {p.stem for p in out.glob('fileid_*.wav')} == {
            f'fileid_{i}' for i in range(1, plan['expected']+1)}
        wandb.update(status='evaluating', config=plan)
        save(out/'wandb_evaluation_metrics.json', wandb)
        run_phase('quality', 'run_urgent_quality_single_npu.sh')
        run_phase('asr', 'run_urgent_asr_4npu.sh')
        result = collect(plan)
        if result is None:
            raise RuntimeError('Metrics missing after local scorer completion')
        result.update(model=plan['model_name'], runtime='local_docker',
                      inference_container=plan['inference_job'], phases=state['phases'])
        save(out/'metrics_summary.json', result)
        score = result['scores']
        rows = plan['comparison_rows'] + [dict(label='修复管线 Clean GT（本次）', scores=score)]
        keys = ['SIG','BAK','OVRL','P808','UTMOS','NISQA_MOS','CAcc','WER','CER']
        save(out/'comparison_summary.json', dict(rows=rows, expected=plan['expected'],
             delta_vs_old_clean_gt={k:score[k]-rows[0]['scores'][k] for k in keys}))
        report = '\n## 最终指标（本地完成，逐项核对 1023 条）\n\n'
        report += '| 条件 | '+' | '.join(keys)+' |\n|---|'+'---|'*len(keys)+'\n'
        for row in rows:
            report += '| '+row['label']+' | '+' | '.join(format(row['scores'][k],
                '.4f' if k in ('CAcc','WER','CER') else '.3f') for k in keys)+' |\n'
        with Path(plan['record']).open('a') as handle:
            handle.write(report)
        state.update(status='complete', finished_at=time.time())
        wandb.update(status='complete', summary={'eval/'+k:v for k,v in score.items()})
        print('LOCAL_URGENT_METRICS_COMPLETE', json.dumps(score), flush=True)
    except Exception as error:
        state.update(status='error', error=repr(error))
        wandb.update(status='error', error=repr(error))
        raise
    finally:
        persist()
        save(out/'wandb_evaluation_metrics.json', wandb)


if __name__ == '__main__':
    main()
