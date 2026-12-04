#!/usr/bin/env python3
"""Container G2P preparation, validated packing, then one authorized 8-NPU job.

The local controller uses no NPUs. No training submission happens until all
six languages have complete shards and a verified training index. Submission
intent is persisted; restarting never blindly submits a second job.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enhance_cfm.train import load_config
from enhance_cfm.step_plans import frame_exposure

IMAGE = 'hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6'
METADATA = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005/prepared/metadata')
USER_HOME = '/aistor/sjtu/hpc_stor01/home/chenguanyu'
SHARDS = {'EN': 8, 'ZH': 8, 'DE': 2, 'FR': 4, 'JA': 2, 'KO': 4}


def training_environment(logging_path):
    # set_env.sh adds TBE/compiler modules here; never replace those entries.
    return ('source /usr/local/Ascend/ascend-toolkit/set_env.sh'
            ' && export PYTHONPATH='+shlex.quote(logging_path)+'"${PYTHONPATH:+:$PYTHONPATH}"')


def verify_failed_start(output, state, expected_job):
    if state.get('job_id') != expected_job or state.get('status') != 'needs_inspection':
        raise ValueError('Retry requires the exact registered failed job')
    status = subprocess.run(['vc', 'list', '--job', expected_job, '--show-all'],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    rows = [line.split('|') for line in status.stdout.splitlines()
            if line.strip().startswith(expected_job+'-')]
    if status.returncode or not rows or any(
            len(row) < 2 or row[1].strip() not in {'Error', 'Failed', 'Terminated', 'Canceled'} for row in rows):
        raise RuntimeError('Previous job is not confirmed terminal; refusing duplicate submission')
    metrics = output/'metrics.jsonl'
    if (any(output.glob('**/model*.pt')) or any(output.glob('devices_rank*.json'))
            or (metrics.exists() and metrics.stat().st_size)):
        raise ValueError('Training already made progress; use explicit checkpoint resume instead')
    archive = output/'failed_attempts'/expected_job
    archive.mkdir(parents=True, exist_ok=False)
    (archive/'vc_status.log').write_text(status.stdout)
    logs = subprocess.run(['vc', 'logs', '--task', expected_job+'-master-0', '--lines', '500'],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    (archive/'vc.log').write_text(logs.stdout)
    for name in ('pipeline_state.json', 'source_hashes.json', 'submit.log',
                 'pipeline.log', 'cache_verify.log', 'logging_preflight.log'):
        if (output/name).is_file():
            shutil.copy2(output/name, archive/name)
    return archive


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temp.replace(path)


def source_hashes(config_path):
    paths = {Path(config_path).resolve()}
    for directory in ('enhance_cfm', 'urgent_validation', 'online_degrade_pairs', 'scripts'):
        paths.update((ROOT/directory).glob('*.py'))
    paths.update((ROOT/'configs/phonemes').glob('*'))
    paths.update((ROOT/'configs/degradation').glob('*.yaml'))
    paths.add(ROOT/'scripts/g2p_python.sh')
    paths.add(ROOT/'configs/data/emilia_ovrl340_noise_full.yaml')
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths) if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--container', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/sense_cfm_ascend/g2p_22x1024_10s_20k40k_8npu.yaml')
    parser.add_argument('--submit-training', action='store_true')
    parser.add_argument('--resume-preparing', action='store_true',
                        help='Continue stopped preprocessing, preserving complete and partial caches')
    parser.add_argument('--resume-packed', action='store_true',
                        help='Retry verification of a complete packed cache after an environment failure')
    parser.add_argument('--retry-failed-start', metavar='JOB_ID',
                        help='Retry this confirmed terminal job only if it never completed an update')
    parser.add_argument('--workers-per-shard', type=int, default=1)
    parser.add_argument('--pack-workers', type=int, default=1)
    parser.add_argument('--pack-scratch-root', type=Path, default=Path('/tmp'))
    parser.add_argument('--accept-source-changes', nargs='*', default=[],
                        help='Explicitly reviewed preparation-only files changed since previous launch')
    args = parser.parse_args()
    if args.retry_failed_start:
        args.resume_packed = True
    if args.resume_packed:
        args.resume_preparing = True
    os.chdir(ROOT)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output/'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = output/'pipeline_state.json'
    if state_path.exists() and not args.resume_preparing:
        raise FileExistsError('Pipeline already registered; inspect saved state before restarting')
    if args.resume_preparing and not state_path.is_file():
        raise FileNotFoundError('No pipeline state to resume')
    if args.workers_per_shard < 1:
        raise ValueError('workers-per-shard must be positive')
    cfg = load_config(args.config)
    assert cfg['semantic_tokenizer']['type'] == 'g2p'
    assert cfg['model']['text_alignment'] == 'prefix_pad'
    assert cfg['world_size'] == 8 and cfg['batch']['frames_per_rank'] == 76800
    assert [s['target_updates'] for s in cfg['stages']] == [20000, 60000]
    assert frame_exposure('20k_40k', world_size=8, frames_per_rank=76800)['matches_canonical']
    packed = Path(cfg['data']['recipe']).parent
    if packed.exists() and not args.resume_packed:
        raise FileExistsError(f'Choose a new packed-cache directory: {packed}')
    if args.resume_packed and not (packed/'summary.json').is_file():
        raise FileNotFoundError('Packed cache is not complete')
    cache_root = args.cache_root.resolve()
    cache_root.mkdir(parents=True, exist_ok=args.resume_preparing)
    logging_path = str(output/'logging_dependencies')+':'+str(ROOT)
    prefix = ['docker', 'exec', '-e', 'TORCH_DEVICE_BACKEND_AUTOLOAD=0',
              '-e', 'PYTHONPATH='+logging_path, '-w', str(ROOT), args.container]
    fingerprints = source_hashes(args.config)
    if args.resume_preparing:
        state = json.loads(state_path.read_text())
        allowed_states = ('preparing', 'preparing_paused', 'packing_paused')
        if args.resume_packed:
            allowed_states = ('needs_inspection',)
            if ((not args.retry_failed_start and 'Full cache verification failed' not in state.get('error', ''))
                    or any(s['status'] != 'complete' for s in state['shards'].values())):
                raise ValueError('Inspect non-verification failure before resuming packed data')
        if state['status'] not in allowed_states or (state.get('job_id') and not args.retry_failed_start):
            raise ValueError('Only unsubmitted preparation can be resumed')
        for key, expected in dict(container=args.container, config=str(args.config.resolve()),
                                  output=str(output), cache_root=str(cache_root), packed_cache=str(packed)).items():
            if state[key] != expected:
                raise ValueError(f'Resume configuration differs: {key}')
        previous = json.loads((output/'source_hashes.json').read_text())
        changed = {p for p in previous.keys() | fingerprints.keys() if previous.get(p) != fingerprints.get(p)}
        allowed = {str((ROOT/p).resolve()) for p in args.accept_source_changes}
        preparation_only = {str(ROOT/'scripts/prepare_melo_phonemes.py'), str(Path(__file__).resolve()),
                            str(ROOT/'scripts/pack_g2p_training_cache.py'), str(ROOT/'enhance_cfm/g2p_corpus.py')}
        if not changed <= allowed <= preparation_only:
            raise ValueError(f'Unreviewed source changes before resume: {sorted(changed)}')
        tag = str(time.time_ns())
        save(output/f'pipeline_state.before_resume_{tag}.json', state)
        save(output/f'source_hashes.before_resume_{tag}.json', previous)
        if args.retry_failed_start:
            archive = verify_failed_start(output, state, args.retry_failed_start)
            state.setdefault('retry_history', []).append(dict(job_id=args.retry_failed_start,
                archive=str(archive), time=time.time(), error=state.get('error')))
            state['job_id'] = None
            state.pop('submit_command', None)
            state.pop('submitted_at', None)
        state.setdefault('resume_history', []).append(dict(time=time.time(), previous_pid=state['pid'],
            workers_per_shard=args.workers_per_shard, pack_workers=args.pack_workers,
            reviewed_source_changes=sorted(changed)))
        state.update(pid=os.getpid(), status='preparing', resumed_at=time.time())
        state.pop('error', None)
        state.pop('failed_at', None)
    else:
      state = dict(status='preflight', pid=os.getpid(), image=IMAGE, container=args.container,
        config=str(args.config.resolve()), output=str(output), cache_root=str(cache_root),
        packed_cache=str(packed), created_at=time.time(), shards={}, job_id=None,
        tensorboard_every=cfg['runtime']['tensorboard_every'], wandb_enabled=cfg['wandb']['enabled'])
    save(state_path, state)
    save(output/'source_hashes.json', fingerprints)
    (output/'requested_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    procs = []
    try:
        with (output/'logging_preflight.log').open('w') as log:
            result = subprocess.run(prefix+['python', '-c',
                'from torch.utils.tensorboard import SummaryWriter; print("G2P_LOGGING_READY", flush=True)'],
                stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or 'G2P_LOGGING_READY' not in (output/'logging_preflight.log').read_text():
            raise RuntimeError('TensorBoard preflight failed; inspect logging_preflight.log')
        # These are actual completed in-container parity checks, not promised checks.
        parity = json.loads((ROOT/'runs/melotts_phonemes_20261203/container_cache_parity.json').read_text())
        if parity['records'] != 502 or parity['exact_match'] is not True:
            raise ValueError('Container frontend parity has not passed')
        caches = []
        state['status'] = 'preparing'
        for language, count in SHARDS.items():
            for index in range(count):
                name = f'{language}_{index:02d}'
                cache = cache_root/name
                log_path = cache_root/(name+'.log')
                reusable = None
                if args.resume_preparing:
                    previous = state['shards'][name]
                    cache = Path(previous['cache'])
                    if (cache/'summary.json').is_file():
                        summary = json.loads((cache/'summary.json').read_text())
                        if summary.get('partial') or summary['num_shards'] != count or summary['shard_index'] != index:
                            raise ValueError(f'Unexpected completed cache: {name}')
                        previous.update(status='complete', counts=summary['counts'], hours=summary['hours'])
                        caches.append(cache)
                        continue
                    reusable = cache
                    cache = cache_root/f'{name}_resume_{tag}'
                    log_path = cache_root/(cache.name+'.log')
                command = prefix+['bash', 'scripts/g2p_python.sh', 'scripts/prepare_melo_phonemes.py',
                    '--input-jsonl', str(METADATA/(language+'.jsonl')), '--output-dir', str(cache),
                    '--verify-audio', '--num-shards', str(count), '--shard-index', str(index),
                    '--workers', str(args.workers_per_shard)]
                if reusable:
                    command += ['--reuse-cache', str(reusable)]
                with log_path.open('w') as log:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                procs.append((name, process, cache))
                caches.append(cache)
                state['shards'][name] = dict(pid=process.pid, cache=str(cache), log=str(log_path), status='running',
                    workers=args.workers_per_shard, reuse_cache=str(reusable) if reusable else None)
                save(state_path, state)
        while procs:
            for name, process, cache in procs[:]:
                if process.poll() is None:
                    continue
                if process.returncode or not (cache/'summary.json').is_file():
                    raise RuntimeError(f'Preprocessing failed: {name}; inspect {state["shards"][name]["log"]}')
                summary = json.loads((cache/'summary.json').read_text())
                state['shards'][name].update(status='complete', counts=summary['counts'], hours=summary['hours'])
                procs.remove((name, process, cache))
            save(state_path, state)
            if procs:
                time.sleep(30)
        groups = {}
        for language in SHARDS:
            counts = {}
            for name, row in state['shards'].items():
                if name.startswith(language+'_'):
                    for key, value in row['counts'].items():
                        counts[key] = counts.get(key, 0)+value
            eligible = counts.get('accepted', 0)+counts.get('rejected_frontend_or_input_error', 0)
            if counts.get('accepted', 0) == 0 or counts.get('rejected_frontend_or_input_error', 0) > max(100, .05*eligible):
                raise ValueError(f'Inspect {language} frontend failure rate before training: {counts}')
            groups[language] = counts
        if not args.resume_packed:
            state.update(status='packing', language_counts=groups, pack_workers=args.pack_workers)
            save(state_path, state)
            with (output/'pack.log').open('w') as log:
                result = subprocess.run(prefix+['python', 'scripts/pack_g2p_training_cache.py', '--cache',
                    *map(str, caches), '--output', str(packed), '--workers', str(args.pack_workers),
                    '--scratch-root', str(args.pack_scratch_root)], stdout=log, stderr=subprocess.STDOUT)
            if result.returncode or not (packed/'summary.json').is_file():
                raise RuntimeError('Cache packing failed; inspect pack.log')
        state['dataset'] = json.loads((packed/'summary.json').read_text())
        assert state['dataset']['records'] == sum(r['counts']['accepted'] for r in state['shards'].values())
        recipe = yaml.safe_load((packed/'recipe.yaml').read_text())
        expected_inputs = [dict(cache=str(c.resolve()),
            summary_sha256=hashlib.sha256((c/'summary.json').read_bytes()).hexdigest()) for c in caches]
        if recipe['g2p']['input_caches'] != expected_inputs:
            raise ValueError('Packed cache source membership changed')
        state['status'] = 'verifying'
        save(state_path, state)
        verify = '''
import json, pathlib, yaml
from enhance_cfm.train import load_config
from enhance_cfm.g2p_corpus import load_g2p_duration_tables
from urgent_validation.g2p import load_validation_cache
from enhance_cfm.melo_phonemes import load_vocabulary
cfg=load_config(__import__('sys').argv[1])
manifest=pathlib.Path('configs/evaluation/urgent200_manifest.json')
cache=load_validation_cache(cfg['semantic_tokenizer']['validation_cache'],manifest,
    json.loads(manifest.read_text())['rows'],load_vocabulary(cfg['semantic_tokenizer']['vocabulary']))
specs=yaml.safe_load(pathlib.Path(cfg['data']['recipe']).read_text())['clean_sources']
assert {s['language'] for s in specs}=={'en','zh','de','fr','ja','ko'}
tables=load_g2p_duration_tables(cfg['data']['duration_index'],specs,
    vocab_path=cfg['semantic_tokenizer']['vocabulary'],audio_root=cfg['data']['training_audio_root'],
    source_sha256=cache['source_sha256'])
from torch.utils.tensorboard import SummaryWriter
assert sum(map(len,tables)) == json.loads(pathlib.Path(cfg['data']['recipe']).with_name('summary.json').read_text())['records']
print('G2P_FULL_CACHE_VERIFIED',sum(map(len,tables)),flush=True)
'''
        with (output/'cache_verify.log').open('w') as log:
            result = subprocess.run(prefix+['python', '-c', verify, str(args.config.resolve())],
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or 'G2P_FULL_CACHE_VERIFIED' not in (output/'cache_verify.log').read_text():
            raise RuntimeError('Full cache verification failed; inspect cache_verify.log')
        if source_hashes(args.config) != fingerprints:
            raise RuntimeError('Training/preparation source changed; inspect before submission')
        state['status'] = 'data_ready'
        save(state_path, state)
        if not args.submit_training:
            return
        frontend_check = 'from enhance_cfm.melo_phonemes import MeloPhonemeFrontend; f=MeloPhonemeFrontend(); print("G2P_CONTAINER_READY",f("Das ist ein Test.","de")["phone_ids"])'
        train = ['accelerate', 'launch', '--multi_gpu', '--num_machines', '1', '--num_processes', '8',
            '--mixed_precision', 'bf16', '--num_cpu_threads_per_process', '4', '-m', 'enhance_cfm.train',
            '--config', str(args.config.resolve()), '--step-plan', '20k_40k', '--output', str(output)]
        npu_preflight = ('import tbe; import torch; import torch_npu; '
            'from torch.utils.tensorboard import SummaryWriter; '
            'assert torch.npu.device_count() == 8, torch.npu.device_count(); '
            'torch.npu.set_device(0); x=torch.ones(4, device="npu:0"); '
            'assert (x+x).sum().item() == 8; torch.npu.synchronize(); '
            'print("G2P_NPU_PREFLIGHT_OK", tbe.__file__, flush=True)')
        command = (training_environment(logging_path)+' && cd '+shlex.quote(str(ROOT))+
            ' && export CFM_CPU_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4'
            ' && python -c '+shlex.quote(npu_preflight)+
            ' && hostname && bash scripts/g2p_python.sh -c '+shlex.quote(frontend_check)+
            ' && '+shlex.join(train))
        argv = ['vc', 'submit', '--image', IMAGE, '--partition', 'pdgpu-sjtu-ai',
            '--job', output.name.replace('_', '-'), '--num-task', '1', '--cpu-per-task', '32',
            '--mem-per-task', '384G', '--gpu-per-task', '8', '--volume', USER_HOME+':'+USER_HOME,
            '--cmd', command]
        state.update(status='submitting', submit_command=argv)
        save(state_path, state)
        response = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        (output/'submit.log').write_text(response.stdout)
        match = re.search(r'job-\d+-chenguanyu', response.stdout)
        if response.returncode or not match:
            raise RuntimeError('Ambiguous submission; inspect submit.log, do not blindly resubmit')
        state.update(status='submitted', job_id=match[0], submitted_at=time.time())
        save(state_path, state)
        record = ROOT/'experiment_docs/G2P_PREFIXPAD_TRAINING_20261203.md'
        with record.open('a') as log:
            log.write(f'\n实际提交：`{match[0]}`；完整训练集 {state["dataset"]["records"]:,} 条，'
                      f'{state["dataset"]["hours"]:.3f} 小时。任务状态以 pipeline_state.json 和 VC 为准。\n')
        # Capture actual rank startup and the first loss/TensorBoard event.
        for _ in range(7*24*120):
            status = subprocess.run(['vc','list','--job',match[0],'--show-all'],
                text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
            (output/'vc_status.log').write_text(status.stdout)
            if re.search(r'\|\s*(Error|Failed|Terminated|Canceled)\s*\|',status.stdout):
                raise RuntimeError('Training scheduler reported failure; inspect VC logs')
            metrics = output/'metrics.jsonl'
            if metrics.exists() and metrics.stat().st_size:
                with metrics.open() as handle:
                    first = json.loads(handle.readline())
                audits = sorted(output.glob('devices_rank*.json'))
                events = list((output/'tensorboard').glob('events.out.tfevents.*'))
                if len(audits) == 8 and any(p.stat().st_size > 100 for p in events):
                    response = subprocess.run(['vc','logs','--task',match[0]+'-master-0','--lines','500'],
                        text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
                    (output/'startup.log').write_text(response.stdout)
                    setups = [json.loads(line.split('CFM_TRAINING_SETUP ',1)[1]) for line in
                        response.stdout.splitlines() if 'CFM_TRAINING_SETUP {' in line]
                    if len({s['hostname'] for s in setups}) != 1 or {s['rank'] for s in setups} != set(range(8)):
                        raise RuntimeError('Inspect rank/hostname startup logs before declaring training verified')
                    state.update(status='training_verified', first_update=first, node=setups[0]['hostname'],
                                 verified_at=time.time(), tensorboard=str(output/'tensorboard'))
                    save(state_path, state)
                    with record.open('a') as log:
                        log.write(f'\n8 rank同节点启动已核验：`{state["node"]}`；首步loss='
                                  f'{first["loss"]:.6f}，TensorBoard event已写入。\n')
                    return
            time.sleep(30)
        raise TimeoutError('Training did not start within seven days')
    except BaseException as error:
        state.update(status='needs_inspection', error=repr(error), failed_at=time.time())
        save(state_path, state)
        # Only stop this controller's preprocessing children, never other jobs.
        for _, process, _ in procs:
            if process.poll() is None:
                process.terminate()
        raise


if __name__ == '__main__':
    main()
