"""Complete a registered oracle baseline with the existing URGENT scorers."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from watch_urgent_single_eval import collect, read, save, job_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    args = parser.parse_args()
    plan = read(args.plan)
    out = Path(plan['output'])
    lock = (out / 'evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = out / 'evaluation_state.json'
    state = read(state_path) if state_path.exists() else dict(status='waiting_for_inference', jobs={})
    wandb = dict(project='dream-gsr', name=out.name+'-evaluation', config=plan,
                 status='waiting_for_inference', summary={})

    def wait_job(job):
        while True:
            status = job_status(job, out)
            if status == 'unknown':
                # VC has no task to inspect while quota admission is pending.
                result = subprocess.run(['vc', 'list', '--show-all'],
                    capture_output=True, text=True, timeout=60)
                row = next((line for line in result.stdout.splitlines()
                            if line.split('|')[0].strip() == job), '')
                if row:
                    (out / (job + '.queue.log')).write_text(row + '\n')
                    match = re.search(r'\|\s*(Waiting|Pending|Running|Completed|Error|Failed|Terminated|Canceled)\s*\|', row)
                    if match:
                        status = match.group(1)
                    if status in ('Error', 'Failed', 'Terminated', 'Canceled'):
                        raise RuntimeError('Job requires inspection: ' + row)
            if (state.get('current_job'), state.get('current_job_status')) != (job, status):
                print('JOB_STATUS', job, status, flush=True)
            state.update(current_job=job, current_job_status=status, updated_at=time.time())
            save(state_path, state)
            if status == 'Completed':
                result = subprocess.run(['vc', 'logs', '--task', job+'-master-0', '--lines', '300'],
                    capture_output=True, text=True, timeout=60)
                (out / (job + '.task.log')).write_text(result.stdout + result.stderr)
                return
            time.sleep(60)

    def submit(phase):
        if phase in state['jobs']:
            if 'job_id' not in state['jobs'][phase]:
                raise RuntimeError('Inspect ambiguous prior submission before retrying')
            return state['jobs'][phase]['job_id']
        npu = 1 if phase == 'quality' else 2
        script = 'run_urgent_quality_single_npu.sh' if phase == 'quality' else 'run_urgent_asr_4npu.sh'
        command = 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && cd ' + shlex.quote(plan['workdir'])
        command += ' && test -d ' + shlex.quote(plan['output'])
        command += ' && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ASR_DEVICE_LIST=0,1 bash '
        command += shlex.join(['scripts/'+script, plan['output']])
        cmd = ['vc','submit','--image',plan[phase+'_image'],'--partition','pdgpu-sjtu-ai',
               '--job',plan.get('job_prefix','timuse-ft9k-gt-20261129')+'-'+phase,'--num-task','1',
               '--cpu-per-task','16','--mem-per-task','96G','--gpu-per-task',str(npu),
               '--volume',plan['home']+':'+plan['home'],'--cmd',command]
        state['jobs'][phase] = dict(status='submitting',command=cmd,npu=npu,
                                   parent_job=plan['inference_job'])
        save(state_path,state)
        result = subprocess.run(cmd,capture_output=True,text=True,timeout=120)
        (out/(phase+'_submit.log')).write_text(result.stdout+result.stderr)
        match = re.search(r'job-\d+-chenguanyu',result.stdout)
        if result.returncode or not match:
            raise RuntimeError(f'Inspect {phase} submission; automatic retry disabled')
        job = match.group(0)
        state['jobs'][phase].update(status='submitted',job_id=job)
        save(state_path,state)
        print('SUBMITTED',phase,job,flush=True)
        return job

    try:
        save(out/'wandb_evaluation_metrics.json',wandb)
        wait_job(plan['inference_job'])
        metadata = read(out/'inference_meta.json')
        assert metadata['status']=='complete' and metadata['processed']==1023
        assert metadata['checkpoint']==plan['checkpoint']
        assert metadata['cfg_null_mode']==plan.get('cfg_null_mode', 'token_only')
        assert metadata['cfg_strength']==plan.get('cfg_strength', .5)
        assert metadata['cfm_nfe']==plan.get('cfm_steps', 8)
        assert metadata['cfm_seed']==plan.get('cfm_seed', 0)
        if 'noisy_normalization' in plan:
            assert metadata['noisy_normalization']==plan['noisy_normalization']
            assert metadata['output_peak_guard'] is False and metadata['match_rms'] is True
        assert {p.stem for p in out.glob('fileid_*.wav')}=={f'fileid_{i}' for i in range(1,1024)}
        # Both scorers consume the completed audio independently. Persist and
        # reuse each job ID so restarting this controller never submits twice.
        state['status']='evaluating_quality_and_asr'
        wandb['status']=state['status'];save(out/'wandb_evaluation_metrics.json',wandb)
        jobs={phase:submit(phase) for phase in ('quality','asr')}
        for phase in ('quality','asr'):
            state['status']='evaluating_'+phase
            wandb['status']=state['status'];save(out/'wandb_evaluation_metrics.json',wandb)
            job=jobs[phase]
            wait_job(job)
            state['jobs'][phase]['status']='complete'
            if phase=='quality':
                assert '[DNSMOS]' in (out/(job+'.task.log')).read_text()
                for name in ('_dnsmos.json','_utmos.json','_nisqa.json'):
                    assert (out/'eval_ascend'/name).is_file()
            save(state_path,state)
        result=collect(plan)
        if result is None:
            raise RuntimeError('Metrics incomplete after scorer completion')
        result.update(model=plan.get('model_name','TIMUSE paper CFM FT9k + Clean GT S3 (oracle)'),
                      inference_job=plan['inference_job'],jobs=state['jobs'])
        save(out/'metrics_summary.json',result)
        state.update(status='complete',finished_at=time.time())
        wandb.update(status='complete',summary={'eval/'+key:value for key,value in result['scores'].items()})
        if plan.get('update_gse_baseline_table', True):
            sys.path.insert(0,str(Path(plan['workdir'])/'gse_baseline'))
            from summarize_urgent_baselines import summarize
            summarize()
        score=result['scores']
        keys=['SIG','BAK','OVRL','P808','UTMOS','NISQA_MOS','CAcc','WER','CER']
        text='\n## 最终指标（自动核对 1023 条）\n\n'
        for phase, job in state['jobs'].items():
            text+=f"- {phase}: `{job['job_id']}`，状态 complete，{job['npu']} NPU。\n"
        text+='\n| '+' | '.join(keys)+' |\n'
        text+='|'+'---|'*len(keys)+'\n| '+' | '.join(format(score[k],'.4f' if k in ('CAcc','WER','CER') else '.3f') for k in keys)+' |\n'
        if plan.get('comparison_rows'):
            comparisons = plan['comparison_rows'] + [dict(label='修复管线 Clean GT（本次）', scores=score)]
            text+='\n## 同一 URGENT2026 1023 条对比\n\n'
            text+='| 条件 | '+' | '.join(keys)+' |\n|---|'+'---|'*len(keys)+'\n'
            for row in comparisons:
                text+='| '+row['label']+' | '+' | '.join(format(row['scores'][k],
                    '.4f' if k in ('CAcc','WER','CER') else '.3f') for k in keys)+' |\n'
            save(out/'comparison_summary.json', dict(rows=comparisons,
                delta_vs_old_clean_gt={k:score[k]-comparisons[0]['scores'][k] for k in keys},
                expected=plan['expected']))
        with Path(plan['record']).open('a') as handle:handle.write(text)
        print('TIMUSE_GT_EVALUATION_COMPLETE',json.dumps(score),flush=True)
    except Exception as error:
        state.update(status='error',error=repr(error),updated_at=time.time())
        wandb.update(status='error',error=repr(error))
        raise
    finally:
        save(state_path,state)
        save(out/'wandb_evaluation_metrics.json',wandb)


if __name__=='__main__':
    main()
