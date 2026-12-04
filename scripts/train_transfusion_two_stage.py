#!/usr/bin/env python3
"""Run both Transfusion stages inside one allocated single-node VC task.

--dry-run prints resolved parameters without launching or writing anything.
--resume continues the available stage checkpoint; completed stages are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enhance_joint_cfm.config import load_config, validate_training_resume
from enhance_cfm.step_plans import (StepPlanRequired, apply_transfusion_plan,
                                    plan_details, select_step_plan)


def checkpoint_pointer(directory):
    pointer = directory / 'latest.json'
    if not pointer.exists():
        return None
    info = json.loads(pointer.read_text())
    target = pointer.parent / info['checkpoint']
    if not target.is_file():
        raise FileNotFoundError(f'Incomplete checkpoint pointer: {pointer} -> {target}')
    return pointer, int(info['update']), target


def plan_stages(configs, *, resume, num_processes, allow_world_size_mismatch=False):
    first, second = configs
    if first['training_stage'] != 1 or second['training_stage'] != 2:
        raise ValueError('Expected a Stage 1 config followed by a Stage 2 config')
    validate_training_resume(second, first, first['optim']['max_updates'])
    if Path(first['output_dir']).resolve() == Path(second['output_dir']).resolve():
        raise ValueError('The two stages require separate output directories')
    result = []
    for cfg in configs:
        out = Path(cfg['output_dir'])
        checkpoint = checkpoint_pointer(out)
        if checkpoint:
            if not resume:
                raise FileExistsError(f'{out} already has a checkpoint; use --resume or a new --output-root')
            saved = load_config(out / 'config.json')
            validate_training_resume(cfg, saved, checkpoint[1])
            runtime = json.loads((out / 'runtime.json').read_text())
            if runtime['world_size'] != num_processes and not allow_world_size_mismatch:
                raise ValueError('Resume must use the original number of processes')
            result.append(dict(cfg=cfg, resume=str(checkpoint[0]),
                               skip=checkpoint[1] == cfg['optim']['max_updates']))
        else:
            if out.exists() and any(out.iterdir()):
                raise FileExistsError(f'{out} is nonempty without a checkpoint; choose a new output directory')
            parent = str(Path(first['output_dir']) / 'latest.json') if cfg['training_stage'] == 2 else None
            result.append(dict(cfg=cfg, resume=parent, skip=False))
    # A Stage 2 checkpoint already contains the Stage 1 model and Adam state.
    if checkpoint_pointer(Path(second['output_dir'])):
        result[0]['skip'] = True
    return result


def command(config_path, cfg, processes, resume, smoke, step_plan, init_checkpoint=None,
            allow_exposure_mismatch=False):
    if processes == 1:
        cmd = [sys.executable, '-m', 'enhance_joint_cfm.train']
    else:
        cmd = ['accelerate', 'launch', '--multi_gpu', '--num_machines', '1',
               '--num_processes', str(processes), '--num_cpu_threads_per_process',
               str(cfg['runtime']['cpu_threads']), '-m', 'enhance_joint_cfm.train']
    cmd += ['--config', str(config_path), '--output-dir', cfg['output_dir']]
    cmd += ['--report-to', 'wandb' if cfg['wandb']['enabled'] else 'none',
            '--wandb-mode', cfg['wandb']['mode']]
    if resume:
        cmd += ['--resume', resume]
    elif init_checkpoint:
        cmd += ['--init-checkpoint', str(init_checkpoint)]
    if smoke:
        cmd.append('--smoke')
    cmd += ['--step-plan', step_plan]
    if allow_exposure_mismatch:
        cmd.append('--allow-exposure-mismatch')
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-processes', type=int, default=4)
    parser.add_argument('--report-to', choices=('wandb', 'none'), help='Override configured W&B reporting')
    parser.add_argument('--wandb-mode', choices=('offline', 'online'))
    parser.add_argument('--no-noisy-mel', action='store_true')
    parser.add_argument('--stage1-config', type=Path)
    parser.add_argument('--stage2-config', type=Path)
    parser.add_argument('--step-plan', help='Required curriculum: 20k_40k or 30k_60k')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--init-checkpoint', type=Path, help='Weight-only frozen Dream -> joint initialization for fresh Stage 1')
    parser.add_argument('--verify-joint-init', action='store_true', help='Audit FM-only and S3-only gradients before distributed training')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--allow-world-size-mismatch', action='store_true')
    parser.add_argument('--allow-exposure-mismatch', action='store_true',
                        help='Explicitly permit a non-canonical frame exposure for diagnostics')
    args = parser.parse_args()
    if args.verify_joint_init and not args.init_checkpoint:
        parser.error('--verify-joint-init requires --init-checkpoint')
    if args.num_processes < 1:
        parser.error('--num-processes must be positive')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        parser.error('Run this controller once inside a VC task, outside accelerate launch')
    try:
        step_plan = select_step_plan(args.step_plan)
    except (StepPlanRequired, ValueError) as exc:
        parser.error(str(exc))
    step_plan_info = plan_details(step_plan)
    variant = '_no_noisy' if args.no_noisy_mel else ''
    paths = [getattr(args, f'stage{i}_config') or
             ROOT / f'configs/transfusion/qwen3_06b_prefix_10s{variant}_stage{i}.yaml' for i in (1, 2)]
    paths = [path.resolve() for path in paths]
    configs = [load_config(path) for path in paths]
    for cfg in configs:
        if args.report_to is not None:
            cfg['wandb']['enabled'] = args.report_to == 'wandb'
        if args.wandb_mode:
            cfg['wandb']['mode'] = args.wandb_mode
        apply_transfusion_plan(cfg, step_plan, update_targets=not args.smoke)
    if args.output_root:
        for i, cfg in enumerate(configs, 1):
            cfg['output_dir'] = str(args.output_root.resolve() / f'stage{i}')
    if args.smoke and any(c['optim']['max_updates'] - c['optim']['schedule_start_update'] > 10 for c in configs):
        parser.error('--smoke requires small stage configs (at most 10 updates per stage)')
    plan = plan_stages(configs, resume=args.resume, num_processes=args.num_processes,
                       allow_world_size_mismatch=args.allow_world_size_mismatch)
    for path, item in zip(paths, plan):
        cfg = item['cfg']
        opt = cfg['optim']
        init = args.init_checkpoint if cfg['training_stage'] == 1 and not item['resume'] else None
        cmd = command(path, cfg, args.num_processes, item['resume'], args.smoke, step_plan, init,
                      args.allow_exposure_mismatch)
        if args.allow_world_size_mismatch:
            cmd.append('--allow-world-size-mismatch')
        print('TF_CURRICULUM_PLAN ' + json.dumps(dict(stage=cfg['training_stage'],
            step_plan=step_plan,
            plan_stage_new_updates=step_plan_info[f"stages"][f"stage{cfg['training_stage']}"]["new_updates"],
            plan_stage_nominal_frames=step_plan_info[f"stages"][f"stage{cfg['training_stage']}"]["nominal_frames"],
            plan_stage_estimated_valid_frames=step_plan_info[f"stages"][f"stage{cfg['training_stage']}"]["estimated_valid_frames"],
            skip=item['skip'], resume=item['resume'], init_checkpoint=str(init) if init else None,
            degradation=cfg['data']['degradation'],
            semantic_lr=opt['semantic_lr'], acoustic_lr=opt['acoustic_lr'],
            semantic_warmup=opt['semantic_warmup'], acoustic_warmup=opt['acoustic_warmup'],
            cond_drop_prob=cfg['conditioning']['cond_drop_prob'], cfg_strength='not applicable: training',
            pred_condition_prob=cfg['conditioning']['pred_condition_prob'],
            start_update=opt['schedule_start_update'], end_update=opt['max_updates'],
            frames_per_rank=cfg['batch']['frames_per_rank'],
            accumulation=cfg['batch']['reference_world_size']//args.num_processes,
            max_seconds=cfg['batch']['max_seconds'], internal_batch_splitting=False,
            processes=args.num_processes,
            output=cfg['output_dir'], command=shlex.join(cmd))), flush=True)
    if args.dry_run:
        return
    if configs[0]['batch']['reference_world_size'] % args.num_processes and not args.allow_world_size_mismatch:
        raise ValueError('Process count must divide the reference world size')
    # Stage large base files once before ranks start reading them concurrently.
    cache = Path(tempfile.mkdtemp(prefix='transfusion-bases-'))
    base = None
    if configs[0]['model']['semantic_architecture'] == 'dream7b':
        base = ('dream_path', 'TRANSFUSION_DREAM_PATH')
    elif configs[0]['model']['semantic_architecture'] == 'qwen':
        base = ('qwen_path', 'TRANSFUSION_QWEN_PATH')
    elif configs[0]['model']['semantic_architecture'] == 'ctc_latent_cfm':
        base = ('ctc_path', 'TRANSFUSION_CTC_PATH')
    staging = [('whisper_path', 'TRANSFUSION_WHISPER_PATH'),
               ('s3_path', 'TRANSFUSION_S3_PATH')]
    if base is not None:
        staging.insert(0, base)
    for key, variable in staging:
        original = Path(configs[0][key])
        local = cache / original.name
        if original.is_dir():
            shutil.copytree(original, local, ignore=shutil.ignore_patterns('.cache'))
        else:
            shutil.copyfile(original, local)
        os.environ[variable] = str(local)
    # A TIMUSE checkpoint is a multi-gigabyte zip even though Transfusion
    # consumes only its Dream LoRA tensors.  Copy it once before launching
    # ranks so every rank reads the same node-local file instead of hammering
    # the shared filesystem concurrently.
    timuse_lora_path = configs[0]['model'].get('timuse_lora_path')
    if timuse_lora_path:
        original = Path(timuse_lora_path)
        if not original.is_file():
            raise FileNotFoundError(f'TIMUSE LoRA checkpoint not found: {original}')
        local = cache / original.name
        shutil.copyfile(original, local)
        os.environ['TRANSFUSION_TIMUSE_LORA_PATH'] = str(local)
    os.environ.pop('TRANSFUSION_INIT_CHECKPOINT', None)
    if args.init_checkpoint and not plan[0]['resume'] and not plan[0]['skip']:
        local = cache / 'joint_init.pt'
        shutil.copyfile(args.init_checkpoint, local)
        os.environ['TRANSFUSION_INIT_CHECKPOINT'] = str(local)
        print('TF_INIT_STAGED ' + json.dumps(dict(source=str(args.init_checkpoint), local=str(local))), flush=True)
        if args.verify_joint_init:
            subprocess.run([sys.executable, 'scripts/verify_transfusion_warmstart.py',
                '--config', str(paths[0]), '--init-checkpoint', str(args.init_checkpoint),
                '--output-dir', str(Path(configs[0]['output_dir']).parent / 'initialization_audit')],
                cwd=ROOT, check=True)
    for path, item in zip(paths, plan):
        if item['skip']:
            continue
        cfg = item['cfg']
        init = args.init_checkpoint if cfg['training_stage'] == 1 and not item['resume'] else None
        cmd = command(path, cfg, args.num_processes, item['resume'], args.smoke, step_plan, init,
                      args.allow_exposure_mismatch)
        if args.allow_world_size_mismatch:
            cmd.append('--allow-world-size-mismatch')
        env = os.environ.copy()
        # Never let a stale parent-shell override select another checkpoint.
        env.pop('TRANSFUSION_RESUME_CHECKPOINT', None)
        with tempfile.TemporaryDirectory(prefix='transfusion-stage-resume-') as local_dir:
            if item['resume']:
                pointer = Path(item['resume'])
                info = json.loads(pointer.read_text())
                source = pointer.parent / info['checkpoint']
                local = Path(local_dir) / 'resume.pt'
                # Copy once before starting the ranks: no concurrent NFS zip reads.
                shutil.copyfile(source, local)
                env['TRANSFUSION_RESUME_CHECKPOINT'] = str(local)
                print('TF_CHECKPOINT_STAGED ' + json.dumps(dict(source=str(source), local=str(local))), flush=True)
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        checkpoint = checkpoint_pointer(Path(cfg['output_dir']))
        if not checkpoint or checkpoint[1] != cfg['optim']['max_updates']:
            raise RuntimeError(f'Stage {cfg["training_stage"]} did not save its final checkpoint')
        print(f'TF_CURRICULUM_STAGE_COMPLETE stage={cfg["training_stage"]} update={checkpoint[1]}', flush=True)


if __name__ == '__main__':
    main()
