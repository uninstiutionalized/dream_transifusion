"""Dynamic-frame Transfusion training with an invariant effective global batch."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from .config import load_config, validate, validate_training_resume
from .runtime import setup_runtime
from .scalar_logging import ScalarWindow
from enhance_cfm.step_plans import (StepPlanRequired, apply_transfusion_plan,
                                    frame_exposure, select_step_plan)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--report-to', choices=('wandb', 'none'), help='Override configured W&B reporting')
    p.add_argument('--wandb-mode', choices=('offline', 'online'))
    p.add_argument('--step-plan', help='Required curriculum: 20k_40k or 30k_60k')
    p.add_argument('--output-dir')
    p.add_argument('--max-updates', type=int)
    p.add_argument('--stop-after-updates', type=int)
    p.add_argument('--resume')
    p.add_argument('--init-checkpoint', help='Frozen Dream acoustic checkpoint; reset optimizer/updates for joint training')
    p.add_argument('--smoke', action='store_true', help='Exercise enabled condition modes only')
    p.add_argument('--stress', action='store_true', help='Probe extreme duration/frame batches')
    p.add_argument('--benchmark', action='store_true',
                   help='Bounded fresh timing run; skip checkpoint writes (cannot resume)')
    p.add_argument('--allow-cpu', action='store_true')
    p.add_argument('--allow-world-size-mismatch', action='store_true')
    p.add_argument('--allow-exposure-mismatch', action='store_true',
                   help='Explicitly permit a non-canonical frame exposure for a diagnostic or historical run')
    return p


def enabled_modes(cfg):
    if (cfg['model'].get('semantic_architecture', 'qwen') == 'dream7b' and
            cfg['model'].get('semantic_fm_conditioning', 'gt_clean') == 'predicted_token_kv'):
        # The predicted-token experiment re-encodes a generated sequence for
        # every non-null row; validating mode 0 would only duplicate that same
        # path under a misleading "gt" label.
        return [1, 2]
    return [0, 2] if cfg['conditioning']['pred_condition_prob'] == 0 else [0, 1, 2]


@torch.no_grad()
def validation(model, batches, accelerator, cfg):
    model.eval()
    result = {}
    for mode in enabled_modes(cfg):
        values = []
        for batch in batches:
            # All CFM paths have a clean Mel target. Frozen continuous
            # encoders deliberately omit discrete semantic targets/codes.
            forced = torch.full((batch['clean_mel'].shape[0],), mode, device=accelerator.device)
            with accelerator.autocast():
                _, metrics = model(batch, forced_modes=forced)
            semantic = metrics.get('semantic_loss', metrics['ntp_loss'])
            values.append(torch.stack((semantic, metrics['fm_loss'])))
        value = accelerator.reduce(torch.stack(values).mean(0), reduction='mean')
        name = ('gt', 'predicted', 'drop')[mode]
        if cfg['model'].get('semantic_architecture') == 'ctc_latent_cfm':
            result[f'valid/{name}_fm'] = float(value[1])
            continue
        result[f'valid/{name}_semantic'], result[f'valid/{name}_fm'] = value.tolist()
        # Keep the historical validation key for dashboards/checks written for
        # Qwen NTP runs; Dream runs additionally get the explicit DLM name.
        result[f'valid/{name}_ntp'] = result[f'valid/{name}_semantic']
        result[f'valid/{name}_dlm'] = result[f'valid/{name}_semantic']
    model.train()
    return result


def metric_sums(loss, metrics, batch):
    """Additive statistics: utterance-weighted losses and token-weighted accuracy."""
    modes, fm = metrics['modes'], metrics['fm_per_sample']
    count = modes.numel()
    base = loss.detach().new_tensor
    semantic_loss = metrics.get('semantic_loss', metrics['ntp_loss'])
    values = [base(count), loss.detach() * count, semantic_loss * count,
              metrics['fm_loss'] * count, metrics['token_accuracy'] * metrics['token_count'],
              metrics['token_count'], batch['mel_lengths'].sum(), base(batch['audio_seconds']),
              metrics['generated_lengths'].sum(), metrics['generation_capped'].sum()]
    for mode in range(3):
        mask = modes == mode
        values.extend([mask.sum(), (fm * mask).sum()])
    return torch.stack([v.float() for v in values])


def metric_means(sums):
    s = sums.tolist()
    semantic = s[2]/s[0]
    result = dict(samples=int(s[0]), loss=s[1]/s[0], ntp_loss=semantic,
                  semantic_loss=semantic, dlm_loss=semantic, fm_loss=s[3]/s[0],
                  token_accuracy=s[4]/s[5], valid_frames=int(s[6]), audio_seconds=s[7],
                  generated_tokens=int(s[8]), generation_capped=int(s[9]))
    for i, name in enumerate(('gt', 'predicted', 'drop')):
        count, loss = s[10+2*i:12+2*i]
        result['fraction_' + name] = count/s[0]
        if count:
            result['fm_' + name] = loss/count
    return result


def main():
    args_parser = parser()
    args = args_parser.parse_args()
    if args.resume and args.init_checkpoint:
        args_parser.error('--resume and --init-checkpoint are mutually exclusive')
    if args.benchmark and (args.resume or not args.stop_after_updates or not 1 <= args.stop_after_updates <= 100):
        raise ValueError('--benchmark requires a fresh run with --stop-after-updates in 1..100')
    cfg = load_config(args.config)
    if args.report_to is not None:
        cfg['wandb']['enabled'] = args.report_to == 'wandb'
    if args.wandb_mode:
        cfg['wandb']['mode'] = args.wandb_mode
    # Required on every rank before model/data allocation; never silently
    # disable the user's primary training record in a minimal image.
    from torch.utils.tensorboard import SummaryWriter
    # A production run must declare its exposure budget.  Smoke runs still
    # record the choice while preserving their intentionally tiny targets.
    try:
        step_plan = select_step_plan(args.step_plan)
    except (StepPlanRequired, ValueError) as exc:
        args_parser.error(str(exc))
    apply_transfusion_plan(cfg, step_plan, update_targets=not args.smoke)
    if args.output_dir:
        cfg['output_dir'] = str(Path(args.output_dir).resolve())
    if args.max_updates is not None:
        cfg['optim']['max_updates'] = args.max_updates
    validate(cfg)
    if cfg['data']['batching'] != 'dynamic_frames':
        raise ValueError('Use the dynamic_frames stage configs; fixed-item batching was removed')
    if args.stress and (args.resume or not args.stop_after_updates or args.stop_after_updates > 6):
        raise ValueError('Stress mode requires 1..6 fresh diagnostic updates')
    if not args.resume:
        validate_training_resume(cfg)
    setup_runtime(cfg['runtime']['cpu_threads'])
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs
    from .batching import data_signature, reference_batch_slices
    from .data import Frontend, create_loader, fixture_batches
    from .model import build_model
    from .runtime import (seed_all, make_optimizer, set_learning_rates, save_checkpoint,
                          load_checkpoint, build_joint_warmstart, device_audit, sync, canonical_device)
    acc = Accelerator(mixed_precision=cfg['optim']['mixed_precision'],
        kwargs_handlers=[DistributedDataParallelKwargs(
            broadcast_buffers=False,
            gradient_as_bucket_view=cfg['runtime'].get('gradient_as_bucket_view', True))])
    if acc.device.type == 'cpu' and not args.allow_cpu:
        raise RuntimeError('Accelerator required; CPU is only allowed explicitly for debugging')
    if acc.num_processes > 1 and int(os.environ.get('LOCAL_WORLD_SIZE', '1')) != acc.num_processes:
        raise ValueError('Only single-node distributed training is supported')
    bspec = cfg['batch']
    if bspec['micro_frames'] or bspec['micro_max_samples']:
        raise ValueError('Internal microbatch splitting was removed. Use the 10s stage configs; '
                         'historical runs must use their frozen source snapshot.')
    if bspec['reference_world_size'] % acc.num_processes and not args.allow_world_size_mismatch:
        raise ValueError('Physical world size must divide the reference world size; pass --allow-world-size-mismatch')
    # A world-size-mismatch continuation uses the physical sampler directly;
    # keep one forward/backward pass per update (no synthetic accumulation).
    accumulation = 1
    exposure = frame_exposure(cfg['step_plan'], world_size=acc.num_processes,
                              frames_per_rank=bspec['frames_per_rank'],
                              accumulation=accumulation)
    if not exposure['matches_canonical'] and not args.allow_exposure_mismatch:
        raise ValueError(
            'Canonical step-plan exposure mismatch: '
            f"actual {exposure['actual_global_frames_per_update']} vs "
            f"reference {exposure['canonical_global_frames_per_update']} frames/update "
            f"({exposure['ratio_to_canonical']:.6f}x). "
            'Use the canonical 76800 frames/rank for 8 NPU 20k_40k/30k_60k '
            'or explicitly pass --allow-exposure-mismatch for a diagnostic run.'
        )
    seed_all(cfg['seed'])
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and (out / 'latest.json').exists():
        raise FileExistsError('Use --resume or a new output directory')
    print('TF_SETUP ' + json.dumps(dict(rank=acc.process_index, device=str(acc.device),
        world=acc.num_processes, hostname=os.uname().nodename, stage=cfg['training_stage'],
        step_plan=cfg.get('step_plan'),
        frames_per_rank=bspec['frames_per_rank'], accumulation=accumulation,
        global_frame_cap=acc.num_processes*bspec['frames_per_rank'],
        exposure=exposure,
        ctc_condition_source=cfg['model'].get('ctc_condition_source', 'noisy'),
        max_seconds=bspec['max_seconds'], internal_batch_splitting=False,
        max_updates=cfg['optim']['max_updates'])), flush=True)
    if args.init_checkpoint:
        model = build_joint_warmstart(
            os.environ.get('TRANSFUSION_INIT_CHECKPOINT', args.init_checkpoint), cfg, acc.device,
            source_path=args.init_checkpoint)
        print('TF_JOINT_WARMSTART ' + json.dumps(model.initialization['joint_warmstart']), flush=True)
    else:
        model = build_model(cfg, acc.device)
    optimizer = make_optimizer(model, cfg['optim'])
    start, resume_rng = 0, None
    state = dict(cursor=[0, 0], valid_frames=0, audio_seconds=0., samples=0,
                 signature=data_signature(cfg), stress=args.stress)
    if args.resume:
        saved = load_checkpoint(os.environ.get('TRANSFUSION_RESUME_CHECKPOINT', args.resume),
            model, optimizer, acc.process_index, expected_config=cfg,
            world_size=None if args.allow_world_size_mismatch else acc.num_processes)
        start, resume_rng = saved['update'], saved['rng'][acc.process_index]
        previous = saved['data_state']
        if previous['signature'] != state['signature'] or previous['stress'] != args.stress:
            raise ValueError('Resume data signature/stress mode mismatch')
        state = previous
        del saved
        print(f'TF_RESUME update={start} cursor={state["cursor"]}', flush=True)
    else:
        seed_all(cfg['seed'] + acc.process_index)
    if acc.is_main_process:
        (out / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
        (out / 'runtime.json').write_text(json.dumps(dict(device=str(acc.device),
            world_size=acc.num_processes, reference_world_size=bspec['reference_world_size'],
            accumulation=accumulation, batch=bspec, hostname=os.uname().nodename,
            torch=torch.__version__, smoke=args.smoke, stress=args.stress, benchmark=args.benchmark,
            training_stage=cfg['training_stage'], resume=args.resume,
            init_checkpoint=args.init_checkpoint, initialization=model.initialization), indent=2) + '\n')
    model, optimizer = acc.prepare(model, optimizer)
    bare = acc.unwrap_model(model)
    architecture = cfg['model'].get('semantic_architecture', 'qwen')
    # CTC latent experiments use a frozen external encoder and do not need to
    # quantize clean S3 targets.  Avoid loading/running the target tokenizer;
    # the clean Mel target is still produced by the frontend.
    frontend = Frontend(
        cfg, acc.device,
        targets=architecture not in ('ctc_latent_cfm',),
    )
    actual_inputs = {}
    def observe(name):
        def hook(module, inputs):
            if name not in actual_inputs:
                value = inputs[0]
                if value.device != canonical_device(acc.device):
                    raise RuntimeError(f'{name} input misplaced: {value.device}')
                actual_inputs[name] = dict(device=str(value.device), dtype=str(value.dtype),
                                           shape=list(value.shape))
        return hook
    if architecture == 'native_latent_cfm':
        semantic_probe = bare.semantic.model.layers[0].input_norm
        acoustic_probe = bare.acoustic.transformer_blocks[0].attn_norm
    elif architecture == 'ctc_latent_cfm':
        semantic_probe = bare.latent_projector.net[0]
        acoustic_probe = bare.acoustic.transformer_blocks[0].attn_norm
    else:
        semantic_probe = bare.semantic.layers[0].input_layernorm
        acoustic_probe = bare.acoustic.layers[0].input_layernorm
    if architecture == 'native_latent_cfm':
        native_condition = bare.semantic.condition_encoder.semantic_encoder
        whisper_probe = native_condition.whisper.conv1
        condition_projector = native_condition.projector
    elif architecture == 'ctc_latent_cfm':
        whisper_probe = bare.semantic.wav2vec2.feature_extractor.conv_layers[0].conv
        condition_projector = bare.latent_projector.net[1]
    else:
        whisper_probe = bare.condition_encoder.whisper.conv1
        condition_projector = bare.condition_encoder.projector
    hooks = [module.register_forward_pre_hook(observe(name)) for name, module in (
        ('whisper', whisper_probe),
        ('condition_projector', condition_projector),
        ('semantic', semantic_probe),
        ('acoustic', acoustic_probe))]
    loader = create_loader(cfg, num_processes=acc.num_processes, rank=acc.process_index,
                           cursor=state['cursor'], stress=args.stress)
    valid = []
    if cfg['runtime']['valid_every'] > 0:
        for raw_valid in fixture_batches(cfg, durations=(2,), count=cfg['runtime']['valid_batches']):
            valid.append(frontend(raw_valid))
    writer = tracker = None
    scalar_window = ScalarWindow(cfg['runtime']['tensorboard_every'], start + 1)
    if acc.is_main_process:
        writer = SummaryWriter(str(out / 'tensorboard'), flush_secs=30)
        if cfg['wandb']['enabled']:
            import wandb
            tracker = wandb.init(project=cfg['wandb']['project'], mode=cfg['wandb']['mode'], dir=str(out),
                name=f'{out.parent.name}-{out.name}', config=cfg)
            (out/'wandb_run.json').write_text(json.dumps(dict(id=tracker.id, mode=cfg['wandb']['mode'],
                project=cfg['wandb']['project'], directory=tracker.dir), indent=2)+'\n')
    iterator = iter(loader)
    if resume_rng is not None:
        from enhance_dream.device import set_rng_state
        random.setstate(resume_rng['python'])
        set_rng_state(resume_rng)
    print(f'TF_DATA_READY rank={acc.process_index}', flush=True)
    audit_done = False
    last_save, update = -1, start
    target = min(cfg['optim']['max_updates'], start + args.stop_after_updates) if args.stop_after_updates else cfg['optim']['max_updates']
    model.train()
    optimizer.zero_grad(set_to_none=True)
    while update < target:
        sync(acc.device)
        begin = time.perf_counter()
        raw = next(iterator)
        data_s = time.perf_counter() - begin
        if update < start + 2:
            with (out/f'pairs_rank{acc.process_index}.jsonl').open('a') as handle:
                for row in raw:
                    meta = row['metadata']
                    handle.write(json.dumps(dict(update=update+1, path=meta['path'],
                        source_index=meta['source_index'], draw_seed=meta['draw_seed'],
                        stage=meta['stage'], cursor=row['cursor'], samples=row['clean'].numel()))+'\n')
        # Execute each original sampler batch once. Only the explicitly chosen
        # reference-world/physical-world accumulation remains (2 for 4/8 NPUs).
        maximum = torch.tensor(math.ceil(max(row['clean'].numel() for row in raw)/256), device=acc.device)
        if acc.num_processes > 1:
            torch.distributed.all_reduce(maximum, op=torch.distributed.ReduceOp.MAX)
        ranges = reference_batch_slices(len(raw), accumulation, int(maximum),
                                       frame_budget=bspec['frames_per_rank'])
        if max(row['clean'].numel() for row in raw) > round(bspec['max_seconds'] * 24000):
            raise ValueError('Decoded audio exceeded the configured crop duration')
        set_learning_rates(optimizer, cfg['optim'], update)
        sums = torch.zeros(16, device=acc.device)
        frontend_s = 0.
        for index, (left, right) in enumerate(ranges):
            t0 = time.perf_counter()
            with acc.autocast():
                batch = frontend(raw[left:right])
            frontend_s += time.perf_counter() - t0
            forced = None
            if args.smoke:
                options = torch.tensor(enabled_modes(cfg), device=acc.device)
                forced = options[(torch.arange(right-left, device=acc.device) + left + update + acc.process_index) % len(options)]
            context = acc.no_sync(model) if index < len(ranges)-1 else nullcontext()
            with context:
                with acc.autocast():
                    loss, metrics = model(batch, p_pred=cfg['conditioning']['pred_condition_prob'],
                        p_drop=cfg['conditioning']['cond_drop_prob'], forced_modes=forced,
                        ntp_weight=cfg['optim']['ntp_weight'], fm_weight=cfg['optim']['fm_weight'])
                if not bool(loss.isfinite()):
                    raise FloatingPointError('Nonfinite Transfusion training loss')
                # Both losses average utterances. DDP averages equal-sized ranks.
                acc.backward(loss * ((right-left)/len(raw)))
            sums += metric_sums(loss, metrics, batch)
            del loss, metrics, batch
        if not audit_done:
            report = device_audit(bare, frontend, acc.device, require_grad=True)
            report['actual_inputs'] = actual_inputs
            for hook in hooks:
                hook.remove()
            (out / f'devices_rank{acc.process_index}.json').write_text(json.dumps(report, indent=2) + '\n')
            audit_done = True
        norm = acc.clip_grad_norm_(model.parameters(), cfg['optim']['max_grad_norm'])
        if not bool(norm.isfinite()):
            raise FloatingPointError('Nonfinite gradient norm')
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        update += 1
        record = metric_means(acc.reduce(sums, reduction='sum'))
        if architecture == 'ctc_latent_cfm':
            for key in ('ntp_loss', 'semantic_loss', 'dlm_loss', 'token_accuracy'):
                record.pop(key, None)
        for key in ('valid_frames', 'audio_seconds', 'samples'):
            state[key] += record[key]
        cursors = {tuple(row['cursor']) for row in raw}
        # With a physical-world continuation the sampler is regenerated for
        # the new rank count, so its per-ticket next cursors can differ by one
        # slot. Persist the furthest cursor to make the next resume progress.
        state['cursor'] = list(max(cursors))
        sync(acc.device)
        record.update(update=update, stage=cfg['training_stage'], rank=acc.process_index,
            stage_update=update-cfg['optim']['schedule_start_update'], step_s=time.perf_counter()-begin,
            data_s=data_s, frontend_enqueue_s=frontend_s, accumulation_batches=len(ranges),
            forward_backward_passes=len(ranges),
            local_samples=len(raw), max_mel_frames=int(maximum), grad_norm=float(norm),
            consumed_audio_hours=state['audio_seconds']/3600, cursor=state['cursor'],
            **{f'lr_{g["name"]}': g['lr'] for g in optimizer.param_groups})
        if acc.device.type in ('npu', 'cuda'):
            api = getattr(torch, acc.device.type)
            record.update(peak_allocated_gib=api.max_memory_allocated()/2**30,
                          peak_reserved_gib=api.max_memory_reserved()/2**30)
        with (out / f'train_rank{acc.process_index}.jsonl').open('a') as handle:
            handle.write(json.dumps(record) + '\n')
        if update % cfg['runtime']['log_every'] == 0:
            print('TF_STEP ' + json.dumps(record), flush=True)
        scalars = {'train/' + key: value for key, value in record.items() if isinstance(value, (float, int))}
        if writer:
            window = scalar_window.add(scalars, update, final=update == target)
            if window is not None:
                for key, value in window.items():
                    writer.add_scalar(key, value, update)
        if tracker:
            tracker.log(scalars, step=update)
        if valid and update % cfg['runtime']['valid_every'] == 0:
            result = validation(model, valid, acc, cfg)
            if writer:
                for key, value in result.items():
                    writer.add_scalar(key, value, update)
            if tracker:
                tracker.log(result, step=update)
            print('TF_VALID ' + json.dumps(result), flush=True)
        from urgent_validation.queue import due as urgent_validation_due, enqueue
        urgent_due = urgent_validation_due(update, diagnostic=args.benchmark or args.smoke or args.stress)
        if not args.benchmark and (update % cfg['runtime']['save_every'] == 0 or urgent_due):
            checkpoint = save_checkpoint(model, optimizer, cfg, update, acc, out, state)
            if acc.is_main_process and urgent_due:
                enqueue(checkpoint, update, 'continuous', cfg)
            last_save = update
        del raw
    loader.batch_sampler.close()
    # A bounded benchmark must stop at its requested update count. Draining
    # the worker iterator would scan the remainder of the epoch and can make
    # a two-step diagnostic look like a full data pass.
    if not args.benchmark:
        for _ in iterator:
            pass
    if hasattr(iterator, '_shutdown_workers'):
        iterator._shutdown_workers()
    if not args.benchmark and last_save != update:
        save_checkpoint(model, optimizer, cfg, update, acc, out, state)
    if writer:
        writer.close()
    if tracker:
        tracker.finish()
    print(f'TF_COMPLETE rank={acc.process_index} update={update}', flush=True)
    acc.end_training()


if __name__ == '__main__':
    main()
