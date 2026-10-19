"""Continue the registered URGENT Transfusion evaluation after inference finishes.

Run on the login host, which has VC credentials. No NPU is reserved while
waiting. The plan registers existing jobs; submitted metric job IDs are saved
immediately, and a process lock prevents duplicate controllers.
"""

import argparse
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import time


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def ready(entry):
    output = Path(entry['output'])
    metadata = output / 'inference_meta.json'
    if not metadata.is_file():
        return False
    try:
        value = read_json(metadata)
    except json.JSONDecodeError:
        return False  # The inference process may still be writing this file.
    if value.get('processed') != 1023:
        raise ValueError(f'Incomplete inference metadata: {metadata}')
    if (value.get('checkpoint'), value.get('steps'), value.get('cfg_strength')) != (entry['checkpoint'], 8, 0.5):
        raise ValueError(f'Unexpected inference settings: {metadata}')
    expected = {f'fileid_{i}' for i in range(1, 1024)}
    if {p.stem for p in output.glob('fileid_*.wav')} != expected:
        raise ValueError(f'Unexpected audio IDs: {output}')
    return True


def submit(plan, state, state_path, key, image, node, command, cpus=32, memory='256G'):
    if key in state['jobs']:
        return
    args = [
        'vc', 'submit', '--image', image, '--partition', 'pdgpu-sjtu-ai',
        '--job', key + '-tf-20261015', '--num-task', '1',
        '--cpu-per-task', str(cpus), '--mem-per-task', memory,
        '--gpu-per-task', '4', '--nodelist', node,
        '--volume', f"{plan['home']}:{plan['home']}",
        '--cmd', 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && cd '
        + shlex.quote(plan['workdir']) + ' && ' + command,
    ]
    # A failed/ambiguous submission is left for inspection, never blindly retried.
    state['jobs'][key] = {'status': 'submitting', 'node': node, 'command': args}
    save_json(state_path, state)
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=120)
    print(result.stdout, flush=True)
    match = re.search(r'job-\d+-chenguanyu', result.stdout)
    if result.returncode or not match:
        state['jobs'][key].update(status='submission_error', response=result.stdout)
        save_json(state_path, state)
        raise RuntimeError(f'Inspect submission for {key}; automatic retry disabled')
    state['jobs'][key].update(status='submitted', job_id=match[0])
    save_json(state_path, state)


def collect(plan):
    rows = []
    for entry in plan['runs']:
        directory = Path(entry['output']) / 'eval_ascend'
        files = [directory / name for name in (
            '_dnsmos.json', '_utmos.json', '_nisqa.json',
            'urgent2026/urgent2026_metrics.json')]
        if not all(path.is_file() for path in files):
            return None
        try:
            dns, utmos, nisqa, asr = map(read_json, files)
        except json.JSONDecodeError:
            return None
        if asr['num_utterances'] != 1023:
            raise ValueError(f'Incomplete ASR metrics: {directory}')
        rows.append({**entry, 'dnsmos': dns, 'utmos': utmos, 'nisqa': nisqa, 'asr': asr})
    return rows


def check_jobs(plan, state):
    ids = [x['inference_job'] for x in plan['runs'] if 'inference_job' in x]
    ids += [x['job_id'] for x in state['jobs'].values() if 'job_id' in x]
    for job in ids:
        result = subprocess.run(['vc', 'list', '--job', job, '--show-all'],
                                text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=60)
        if result.returncode:
            print(f'Status query failed: {job}: {result.stdout}', flush=True)
            continue
        if re.search(r'\|\s*(Error|Failed|Terminated|Canceled)\s*\|', result.stdout):
            raise RuntimeError(f'Job requires inspection: {result.stdout}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    plan = read_json(args.plan)
    state_path = args.plan.with_name('evaluation_state.json')
    if args.dry_run:
        for entry in plan['runs']:
            print(entry['step'], 'reuse' if entry.get('reuse') else f'ready={ready(entry)}', entry['output'])
        print('Submissions disabled; expected resources: 4 NPU per metric job.')
        return
    lock = args.plan.with_suffix('.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = read_json(state_path) if state_path.exists() else {
        'jobs': plan.get('existing_metric_jobs', {}), 'started_at': time.time(),
    }
    for key, job in state['jobs'].items():
        if 'job_id' not in job:
            raise RuntimeError(f'Unresolved prior submission: {key}')
    save_json(state_path, state)
    deadline = time.time() + 24 * 3600
    next_check = time.time() + 300
    new_runs = [x for x in plan['runs'] if not x.get('reuse')]
    while time.time() < deadline:
        finished = []
        for entry in new_runs:
            if not ready(entry):
                continue
            finished.append(entry)
            command = 'OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 '
            command += 'ASR_DEVICE_LIST=0,1,2,3 bash scripts/run_urgent_asr_4npu.sh '
            command += shlex.quote(entry['output'])
            submit(plan, state, state_path, f"asr-{entry['step']}",
                   plan['asr_image'], entry['node'], command)
        if len(finished) == len(new_runs):
            # One 4-NPU job scores the three outputs in parallel on NPU 0/1/2;
            # ASR is already scheduled separately in its ESPnet image.
            names = ' '.join(Path(x['output']).name for x in new_runs)
            command = 'RUN_URGENT_ASR=0 CFM_QUALITY_NAMES=' + shlex.quote(names)
            command += ' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 '
            command += 'bash scripts/run_cfm_quality_4npu.sh ' + shlex.quote(plan['output_root'])
            submit(plan, state, state_path, 'quality-all', plan['quality_image'],
                   plan['quality_node'], command)
        rows = collect(plan)
        if rows is not None:
            save_json(args.plan.with_name('metrics_summary.json'), rows)
            lines = ['# URGENT Transfusion：10k / 20k / 30k / 40k', '',
                     '1023 条；自身语义支路端到端生成；FM 8 步、CFG 0.5、10 s 窗口/1 s 重叠。', '',
                     '| checkpoint | OVRL | UTMOS | NISQA MOS | CAcc | WER | CER |',
                     '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
            for row in rows:
                lines.append(f"| {row['step']} | {row['dnsmos']['OVRL']:.3f} | "
                             f"{row['utmos']['UTMOS']:.3f} | {row['nisqa']['NISQA_MOS']:.3f} | "
                             f"{row['asr']['CAcc']:.4f} | {row['asr']['WER']:.4f} | {row['asr']['CER']:.4f} |")
            lines += ['', '配置、checkpoint、输出路径和作业见同目录 evaluation_plan.json / evaluation_state.json。']
            args.plan.with_name('metrics_summary.md').write_text('\n'.join(lines) + '\n')
            state['status'] = 'complete'
            save_json(state_path, state)
            print('ALL_TRANSFUSION_METRICS_COMPLETE', flush=True)
            return
        if time.time() >= next_check:
            check_jobs(plan, state)
            next_check = time.time() + 300
        print(f"Waiting: {len(finished)}/{len(new_runs)} new inference outputs ready", flush=True)
        time.sleep(60)
    raise TimeoutError('Evaluation controller reached 24 hours; inspect registered jobs')


if __name__ == '__main__':
    main()
