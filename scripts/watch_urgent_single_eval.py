"""Finish one registered URGENT inference with quality (1 NPU) and ASR (4 NPUs).

Runs on the login host. The plan must name an already submitted inference job.
No node is pinned, and each metric job uses a single VC task. Submission intents
are persisted before calling VC; ambiguous submissions require inspection.
"""
import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import time


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def ready(plan):
    output = Path(plan['output'])
    meta = output / 'inference_meta.json'
    if not meta.exists():
        return False
    try:
        value = read(meta)
    except json.JSONDecodeError:
        return False
    for key in ('checkpoint', 'semantic_steps', 'steps', 'cfg_strength',
                'chunk_seconds', 'overlap_seconds', 'num_shards'):
        if value[key] != plan[key]:
            raise ValueError(f'Unexpected inference {key}: {value[key]}')
    expected = {f'fileid_{i}' for i in range(1, plan['expected'] + 1)}
    if value['processed'] != plan['expected'] or {p.stem for p in output.glob('fileid_*.wav')} != expected:
        raise ValueError('Inference output is incomplete or contains unexpected audio IDs')
    return True


def submit(plan, state, state_path, key):
    if key in state['jobs']:
        return
    quality = key == 'quality'
    npu, cpus, memory = (1, 16, '64G') if quality else (4, 32, '128G')
    script = 'run_urgent_quality_single_npu.sh' if quality else 'run_urgent_asr_4npu.sh'
    command = ('source /usr/local/Ascend/ascend-toolkit/set_env.sh && cd '
               + shlex.quote(plan['workdir']) + ' && hostname && npu-smi info && '
               + 'test -d ' + shlex.quote(plan['output'])
               + ' && test -f scripts/' + script + ' && '
               + 'OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 '
               + 'bash scripts/' + script + ' ' + shlex.quote(plan['output']))
    args = ['vc', 'submit', '--image', plan[key + '_image'], '--partition', 'pdgpu-sjtu-ai',
            '--job', plan['job_prefix'] + '-' + key, '--num-task', '1',
            '--cpu-per-task', str(cpus), '--mem-per-task', memory,
            '--gpu-per-task', str(npu), '--volume', plan['home'] + ':' + plan['home'],
            '--cmd', command]
    state['jobs'][key] = {'status': 'submitting', 'command': args, 'npu': npu,
                          'parent_job': plan['inference_job'], 'submitted_at': time.time()}
    save(state_path, state)
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=120)
    Path(plan['output'], key + '_submit.log').write_text(result.stdout)
    print(result.stdout, flush=True)
    match = re.search(r'job-\d+-chenguanyu', result.stdout)
    if result.returncode or not match:
        state['jobs'][key].update(status='submission_error', response=result.stdout)
        save(state_path, state)
        raise RuntimeError(f'Inspect {key} submission; automatic retry disabled')
    state['jobs'][key].update(status='submitted', job_id=match[0])
    save(state_path, state)


def job_status(job, output):
    result = subprocess.run(['vc', 'list', '--job', job, '--show-all'], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    (output / (job + '.status.log')).write_text(result.stdout)
    if result.returncode:
        print(f'Status query failed: {job}: {result.stdout}', flush=True)
        return 'unknown'
    match = re.search(r'\|\s*(Running|Pending|Completed|Error|Failed|Terminated|Canceled)\s*\|', result.stdout)
    status = match[1] if match else 'unknown'
    if status in ('Error', 'Failed', 'Terminated', 'Canceled'):
        raise RuntimeError(f'Job requires inspection: {result.stdout}')
    return status


def collect(plan):
    directory = Path(plan['output']) / 'eval_ascend'
    paths = [directory / name for name in ('_dnsmos.json', '_utmos.json', '_nisqa.json',
                                            'urgent2026/urgent2026_metrics.json')]
    if not all(p.is_file() for p in paths):
        return None
    try:
        dns, utmos, nisqa, asr = map(read, paths)
    except json.JSONDecodeError:
        return None
    expected = {f'fileid_{i}' for i in range(1, plan['expected'] + 1)}
    for name in ('_dnsmos', '_utmos', '_nisqa'):
        with (directory / (name + '.csv')).open() as handle:
            rows = [r for r in csv.DictReader(handle) if r['filename'] != 'Average']
        if len(rows) != len(expected) or {Path(r['filename']).stem for r in rows} != expected:
            raise ValueError(f'Incomplete or duplicate metric rows: {name}')
        if not all(math.isfinite(float(v)) for r in rows for k, v in r.items() if k != 'filename'):
            raise ValueError(f'Nonfinite quality metric: {name}')
    if asr['num_utterances'] != plan['expected']:
        raise ValueError('Incomplete ASR metrics')
    scores = {**dns, **utmos, **nisqa, **{k: asr[k] for k in ('CAcc', 'WER', 'CER')}}
    if not all(math.isfinite(float(v)) for v in scores.values()):
        raise ValueError('Nonfinite aggregate metric')
    return {'checkpoint': plan['checkpoint'], 'update': plan['step'],
            'output': plan['output'], 'num_utterances': plan['expected'],
            'scores': scores, 'metric_files': list(map(str, paths))}


def render_record(plan, state, result=None):
    lines = ['# Dream-7B Transfusion 90k URGENT 评测（2026-10-30）', '',
             'Dream-7B DLM latent 条件 + Transfusion 声学分支；两阶段累计 90,000 updates。', '',
             f"- Checkpoint：`{plan['checkpoint']}`",
             '- 训练记录：[30k + 60k](TRANSFUSION_DREAM7B_30K60K_10S_NPU_20261019.md)。',
             '- 第二阶段训练配置：semantic/acoustic LR `1e-5/2e-5`，warmup `0/0`，`cond_drop_prob=0.2`；语义分支冻结。',
             '- 本次推理和纯评测不启用学习率、warmup 或随机条件丢弃。',
             '- 推理：Dream 2 步、FM 8 步、temperature 0、CFG 0.5（CLI 显式覆盖，与 checkpoint 相同）；10 秒窗口、1 秒重叠。',
             '- 单 task 4 NPU，各卡 batch=1，逻辑设备 0–3；不指定节点；checkpoint 先复制到节点本地。',
             '- 启用 NPU fused attention、varlen、native GQA、fused RoPE；设备审计见各 shard/summary.json。',
             '- seed=0；文件按字典序 round-robin 分四片，每片使用 seed+片内序号，chunk 再加序号。',
             f"- 输入（1023 条）：`{plan['input']}`",
             f"- 输出：`{plan['output']}`", '',
             '## 作业与状态', '', f"控制器状态：`{state.get('status', 'waiting')}`。", '',
             f"- 推理：`{plan['inference_job']}`；镜像 `{plan['inference_image']}`；4 NPU；状态 `{state.get('inference_status', 'submitted')}`。"]
    for key, npu in (('quality', 1), ('asr', 4)):
        item = state['jobs'].get(key, {})
        lines.append(f"- {key}：`{item.get('job_id', '等待推理完成自动提交')}`；{npu} NPU；"
                     f"状态 `{item.get('status', 'waiting')}`；镜像 `{plan[key + '_image']}`；parent `{plan['inference_job']}`。")
    lines += ['', '## 指标口径', '',
              'DNSMOS CPU ONNX（8 workers）；UTMOS22 strong 在 NPU 逐条计算；NISQA nisqa.tar 在 NPU、batch=8。'
              'ASR 使用 OWSM v3.1 EBF，4 卡各自逐条解码，beam=5、oracle language、whisper_basic，CAcc=1−CER。'
              '纯指标评测的 CFG 不适用，使用上述 CFG 0.5 推理输出。', '',
              '质量作业出现 `[DNSMOS]` 后才提交 ASR。控制器不占 NPU；状态、命令、task 日志保存于输出目录。', '',
              '原始指标：`eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json`、'
              '`eval_ascend/urgent2026/urgent2026_metrics.json`；每项检查 1023 条后汇总到 `metrics_summary.json`。', '']
    if result:
        s = result['scores']
        lines += ['| 训练组 | checkpoint | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | DNSMOS P808 | UTMOS | NISQA MOS | CAcc | WER | CER |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
                  '| SenSE 新数据全噪声 | 87.5k | 3.375 | 4.054 | 3.118 | 3.685 | 2.618 | 3.438 | 0.8102 | 0.3271 | 0.1898 |',
                  f"| Dream-7B Transfusion | 90k | {s['SIG']:.3f} | {s['BAK']:.3f} | {s['OVRL']:.3f} | {s['P808']:.3f} | {s['UTMOS']:.3f} | {s['NISQA_MOS']:.3f} | {s['CAcc']:.4f} | {s['WER']:.4f} | {s['CER']:.4f} |", '']
    else:
        lines += ['指标尚未齐全，不能据此判断模型效果。', '']
    Path(plan['record']).write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    plan = read(args.plan)
    output = Path(plan['output'])
    state_path = output / 'evaluation_state.json'
    if args.dry_run:
        print(f"Inference ready={ready(plan)}; quality=1 NPU; ASR=4 NPU; no fixed nodes")
        return
    lock = (output / 'evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = read(state_path) if state_path.exists() else {'jobs': {}, 'started_at': time.time()}
    for key, job in state['jobs'].items():
        if 'job_id' not in job:
            raise RuntimeError(f'Inspect unresolved prior submission: {key}')
    deadline, next_check = time.time() + 48 * 3600, 0
    try:
        while time.time() < deadline:
            state['status'] = 'evaluating' if ready(plan) else 'waiting_for_inference'
            if state['status'] == 'evaluating':
                submit(plan, state, state_path, 'quality')
                if not state.get('quality_path_verified'):
                    result = subprocess.run(['vc', 'logs', '--task', state['jobs']['quality']['job_id'] + '-master-0'],
                                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
                    (output / 'quality_task.log').write_text(result.stdout)
                    state['quality_path_verified'] = result.returncode == 0 and '[DNSMOS]' in result.stdout
                if state.get('quality_path_verified'):
                    submit(plan, state, state_path, 'asr')
            result = collect(plan)
            if result:
                save(output / 'metrics_summary.json', result)
                state['status'] = 'complete'
                save(state_path, state)
                render_record(plan, state, result)
                print('ALL_URGENT_METRICS_COMPLETE', flush=True)
                return
            if time.time() >= next_check:
                state['inference_status'] = job_status(plan['inference_job'], output)
                if state['inference_status'] == 'Completed' and not ready(plan):
                    raise RuntimeError('Inference job completed without valid output metadata')
                for key, job in state['jobs'].items():
                    job['status'] = job_status(job['job_id'], output)
                    response = subprocess.run(['vc', 'logs', '--task', job['job_id'] + '-master-0'],
                                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
                    (output / (key + '_task.log')).write_text(response.stdout)
                next_check = time.time() + 300
            state['updated_at'] = time.time()
            save(state_path, state)
            render_record(plan, state)
            print(state['status'], {k: v.get('job_id') for k, v in state['jobs'].items()}, flush=True)
            time.sleep(30)
        raise TimeoutError('Controller reached 48 hours; inspect registered jobs')
    except Exception as exc:
        state.update(status='error', error=repr(exc), updated_at=time.time())
        save(state_path, state)
        render_record(plan, state)
        raise


if __name__ == '__main__':
    main()
