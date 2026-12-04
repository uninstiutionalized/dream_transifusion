"""Cold-start SenSE CFM with multilingual pairs, curriculum and audio accounting."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import yaml
from .batching import FrameSampler, learning_rate, stage_for_progress, training_finished
from .step_plans import StepPlanRequired, apply_cfm_plan, frame_exposure, select_step_plan
from enhance_joint_cfm.batching import load_duration_tables


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    for field in ('recipe', 'duration_index'):
        config['data'][field] = str(Path(config['data'][field]).resolve())
    for stage in config['stages']:
        stage['degradation'] = str(Path(stage['degradation']).resolve())
    if config.get('semantic_tokenizer', {}).get('type') == 'g2p':
        token = config['semantic_tokenizer']
        for key in ('vocabulary', 'frontend_config', 'validation_cache'):
            token[key] = str(Path(token[key]).resolve())
        from .melo_phonemes import load_vocabulary
        token['vocabulary_sha256'] = load_vocabulary(token['vocabulary'])['sha256']
        policy = yaml.safe_load(Path(token['frontend_config']).read_text())
        if (config['batch']['max_seconds'] != 10. or policy['data']['random_crop']
                or policy['acoustic_condition'] != 'noisy_mel'
                or config['model']['text_dim'] != policy['embedding']['text_dim']):
            raise ValueError('G2P requires complete <=10s utterances, noisy Mel and matching text_dim')
        token['frontend_policy'] = policy
    return config


def signature(config, world, stress):
    semantic = {k: v for k, v in config.items() if k not in ('runtime', 'wandb', 'sense_src')}
    semantic['world_size'] = world
    semantic['stress'] = stress
    semantic['smoke_stage_updates'] = config['runtime']['smoke_stage_updates']
    semantic['precision'] = config['runtime']['mixed_precision']
    recipe = yaml.safe_load(Path(config['data']['recipe']).read_text())
    semantic['recipe'] = recipe
    semantic['descriptors'] = [json.loads(Path(s['filelist']).read_text()) for s in recipe['clean_sources']]
    semantic['duration_index'] = json.loads(Path(config['data']['duration_index']).read_text())
    semantic['policies'] = [yaml.safe_load(Path(s['degradation']).read_text()) for s in config['stages']]
    return hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--step-plan', help='Required curriculum: 20k_40k or 30k_60k')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    p.add_argument('--stop-after-updates', type=int)
    p.add_argument('--stress', action='store_true')
    p.add_argument('--allow-exposure-mismatch', action='store_true',
                   help='Explicitly permit a non-canonical frame exposure for a diagnostic or historical run')
    args = p.parse_args()
    cfg = load_config(args.config)
    if cfg.get('semantic_tokenizer', {}).get('type') == 'g2p':
        for path in (cfg['data']['recipe'], cfg['data']['duration_index'],
                     cfg['semantic_tokenizer']['validation_cache']):
            if not Path(path).is_file():
                raise FileNotFoundError(f'G2P cache not prepared: {path}; see docs/G2P_CFM_TRAINING.md')
        from urgent_validation.g2p import load_validation_cache
        from urgent_validation.queue import settings, absolute
        from .melo_phonemes import load_vocabulary
        manifest = absolute(settings()['dataset'])
        validation = load_validation_cache(cfg['semantic_tokenizer']['validation_cache'], manifest,
            json.loads(manifest.read_text())['rows'],
            load_vocabulary(cfg['semantic_tokenizer']['vocabulary']))
        cfg['semantic_tokenizer']['source_sha256'] = validation['source_sha256']
        cfg['semantic_tokenizer']['validation_cache_sha256'] = hashlib.sha256(
            Path(cfg['semantic_tokenizer']['validation_cache']).read_bytes()).hexdigest()
    try:
        step_plan = select_step_plan(args.step_plan)
    except (StepPlanRequired, ValueError) as exc:
        p.error(str(exc))
    apply_cfm_plan(cfg, step_plan, update_targets=not args.stress)
    exposure = frame_exposure(
        cfg['step_plan'], world_size=cfg['world_size'],
        frames_per_rank=cfg['batch']['frames_per_rank'], accumulation=1)
    if not exposure['matches_canonical'] and not args.allow_exposure_mismatch:
        raise ValueError(
            'Canonical step-plan exposure mismatch: '
            f"actual {exposure['actual_global_frames_per_update']} vs "
            f"reference {exposure['canonical_global_frames_per_update']} frames/update "
            f"({exposure['ratio_to_canonical']:.6f}x). "
            'Use the canonical 76800 frames/rank for 8 NPU 20k_40k/30k_60k '
            'or explicitly pass --allow-exposure-mismatch for a diagnostic run.'
        )
    if args.stress and (args.resume or not args.stop_after_updates or args.stop_after_updates > 6):
        raise ValueError('Stress testing requires 1..6 fresh diagnostic updates')
    target_key = 'target_updates' if 'target_updates' in cfg['stages'][0] else 'target_frames'
    if len(cfg['stages']) != 2 or cfg['stages'][0][target_key] >= cfg['stages'][1][target_key]:
        raise ValueError('Require two increasing cumulative training targets')
    if cfg['cfm']['frac_lengths_mask'] != [1., 1.]:
        raise ValueError('This enhancement runner weights loss by all valid frames; require full clean masking')
    import torch
    import torch_npu  # noqa: F401
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, set_seed
    from ema_pytorch import EMA
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter
    from .data import Pairs, collate_pairs, worker_init
    sys.path.insert(0, cfg['sense_src'])
    from sense.model import CFM, DiT
    from sense.model.paper_frontend import PaperFrontend
    from sense.train.train_cfm_paper import rng_state, restore_rng
    from sense.train.cfm_tracking import start_wandb
    tokenizer_cfg = cfg.get('semantic_tokenizer', {})
    tokenizer_type = tokenizer_cfg.get('type', 's3')
    if tokenizer_type == 'longcat_semantic':
        from .longcat_frontend import LongCatSemanticFrontend, validate_longcat_waveform_config
        validate_longcat_waveform_config(tokenizer_cfg)
    elif tokenizer_type == 'g2p':
        from .g2p import G2PFrontend, build_g2p_cfm
        from .g2p_corpus import load_g2p_duration_tables
        from .g2p_data import G2PPairs
    elif tokenizer_type != 's3':
        raise ValueError(f"Unknown semantic_tokenizer.type={tokenizer_type!r}")
    runtime = cfg['runtime']
    torch.set_num_threads(runtime['threads'])
    torch.set_num_interop_threads(1)
    acc = Accelerator(mixed_precision=runtime['mixed_precision'],
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    if acc.device.type != 'npu' or acc.num_processes != cfg['world_size']:
        raise ValueError('Allocated NPU world size differs from config')
    if acc.num_processes > 1 and int(os.environ.get('LOCAL_WORLD_SIZE', '1')) != acc.num_processes:
        raise ValueError('Single-node execution required')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and (out/'model_last.pt').exists():
        raise FileExistsError('Use explicit resume for an existing checkpoint')
    sig = signature(cfg, acc.num_processes, args.stress)
    set_seed(cfg['seed'])
    model_cfg = dict(cfg['model'])
    configured_num_embeds = model_cfg.pop('text_num_embeds', None)
    text_alignment = model_cfg.get('text_alignment', 'prefix_pad')
    if tokenizer_type == 'longcat_semantic':
        tokenizer_num_embeds = int(tokenizer_cfg.get('codebook_size', 8192))
    elif tokenizer_type == 'g2p':
        tokenizer_num_embeds = len(load_vocabulary(tokenizer_cfg['vocabulary'])['symbols'])
    else:
        tokenizer_num_embeds = 4096
    text_num_embeds = int(configured_num_embeds or tokenizer_num_embeds)
    if text_num_embeds != tokenizer_num_embeds:
        raise ValueError(
            f'model.text_num_embeds={text_num_embeds} does not match '
            f'{tokenizer_type} codebook_size={tokenizer_num_embeds}'
        )
    if tokenizer_type == 'g2p':
        model = build_g2p_cfm(cfg, cfm_class=CFM, dit_class=DiT)
    else:
        model = CFM(DiT(**model_cfg, text_num_embeds=text_num_embeds, mel_dim=100),
            mel_spec_kwargs=dict(target_sample_rate=24000, n_mel_channels=100, hop_length=256,
                                 win_length=1024, n_fft=1024, mel_spec_type='bigvgan'), **cfg['cfm'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['stages'][0]['learning_rate'],
                                  betas=(.9, .999), weight_decay=.01, eps=1e-8)
    model, optimizer = acc.prepare(model, optimizer)
    bare = acc.unwrap_model(model)
    ema = EMA(bare, include_online_model=False).to(acc.device) if acc.is_main_process else None
    if tokenizer_type == 'longcat_semantic':
        frontend = LongCatSemanticFrontend(
            acc.device,
            tokenizer_cfg['longcat_root'],
            tokenizer_cfg['checkpoint'],
            runtime['dsp_device'],
            semantic_source=tokenizer_cfg.get('semantic_source', 'clean'),
        )
    elif tokenizer_type == 'g2p':
        frontend = G2PFrontend(acc.device, tokenizer_cfg['vocabulary'], runtime['dsp_device'])
    else:
        frontend = PaperFrontend(acc.device, cfg['s3_root'], runtime['dsp_device'])
    device = next(bare.parameters()).device
    api = torch.npu
    tokenizer = getattr(frontend, 'tokenizer', None) or getattr(frontend, 's3', None)
    if tokenizer is None and tokenizer_type != 'g2p':
        raise RuntimeError('Frontend has no semantic tokenizer module')
    frontend_name = getattr(frontend, 'tokenizer_name', 's3_v1')
    frontend_codebook_size = int(getattr(frontend, 'codebook_size', 4096))
    frontend_token_rate = getattr(frontend, 'token_rate', 50.0)
    modules = [('cfm', bare)] + ([('semantic_tokenizer', tokenizer)] if tokenizer is not None else [])
    for name, module in modules:
        if any(p.device != device for p in module.parameters()):
            raise RuntimeError(f'{name} not on {device}')
    print(
        'CFM_FRONTEND_READY '
        f'tokenizer={frontend_name} '
        f'semantic_source={getattr(frontend, "semantic_source", "clean")} '
        f'codebook={frontend_codebook_size} '
        f'token_rate={frontend_token_rate} '
        f'tokenizer_device={device if tokenizer is not None else "cached_cpu_ids"} dsp_device={frontend.dsp_device} '
        f'waveform_scale={getattr(frontend, "waveform_scale", None)} '
        f'waveform_convention={getattr(frontend, "waveform_convention", None)} '
        f'text_alignment={text_alignment}',
        flush=True,
    )
    mode = {}
    def observe_mode(module, inputs, kwargs):
        mode['drop'] = bool(kwargs['drop_text'])
    bare.transformer.register_forward_pre_hook(observe_mode, with_kwargs=True)
    update, frames, cursor = 0, 0, (0, 0)
    saved_rng = None
    if args.resume:
        path = os.environ.get('CFM_RESUME_CHECKPOINT', str(args.resume))
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if checkpoint.get('format') != 'dream_gsr_cfm_curriculum_v1' or checkpoint['signature'] != sig:
            raise ValueError('Checkpoint architecture/data/recipe/world-size mismatch')
        bare.load_state_dict(checkpoint['model_state_dict'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if ema is not None:
            ema.load_state_dict(checkpoint['ema_model_state_dict'], strict=True)
        update, frames, cursor = checkpoint['update'], checkpoint['audio_frames'], tuple(checkpoint['cursor'])
        saved_rng = checkpoint['rng_states'][acc.process_index]
        del checkpoint
        print(f'CFM_RESUME_LOAD_END rank={acc.process_index} update={update} frames={frames}', flush=True)
    else:
        set_seed(cfg['seed'] + acc.process_index)
    recipe = yaml.safe_load(Path(cfg['data']['recipe']).read_text())
    if tokenizer_type == 'g2p':
        durations = load_g2p_duration_tables(cfg['data']['duration_index'], recipe['clean_sources'],
            vocab_path=tokenizer_cfg['vocabulary'], audio_root=cfg['data']['training_audio_root'],
            diagnostic=bool(runtime['smoke_stage_updates'] or args.stress), verify_hashes=acc.is_main_process,
            source_sha256=tokenizer_cfg['source_sha256'])
        acc.wait_for_everyone()
    else:
        durations = load_duration_tables(cfg['data']['duration_index'], recipe['clean_sources'])
    print(f'CFM_DATA_READY rank={acc.process_index} sources={len(durations)} files={sum(map(len, durations))}', flush=True)
    def make_loader(stage, position):
        sampler = FrameSampler(durations, [s['weight'] for s in recipe['clean_sources']],
            frame_budget=cfg['batch']['frames_per_rank'], max_samples=cfg['batch']['max_samples'],
            max_seconds=cfg['batch']['max_seconds'], window_samples=cfg['batch']['window_samples'],
            world_size=acc.num_processes, rank=acc.process_index, seed=cfg['seed'],
            cursor=position, stress=args.stress)
        kwargs = dict(multiprocessing_context='spawn', persistent_workers=True, prefetch_factor=2) if runtime['num_workers'] else {}
        pairs_type = G2PPairs if tokenizer_type == 'g2p' else Pairs
        loader = DataLoader(pairs_type(cfg, stage), batch_sampler=sampler, collate_fn=collate_pairs,
            worker_init_fn=worker_init, num_workers=runtime['num_workers'],
            generator=torch.Generator().manual_seed(cfg['seed'] + acc.process_index), **kwargs)
        return loader
    def close_loader(loader, iterator):
        # Let CPU workers finish their bounded prefetch queue before teardown.
        # Interrupting a tensor IPC producer during NPU/torch shutdown can abort
        # the worker. These discarded pairs never advance the consumed cursor.
        loader.batch_sampler.close()
        for _ in iterator:
            pass
        if hasattr(iterator, '_shutdown_workers'):
            iterator._shutdown_workers()
    def selected_stage():
        smoke = runtime['smoke_stage_updates']
        return (1 if update < smoke else 2) if smoke else stage_for_progress(cfg, frames, update)
    stage = selected_stage()
    loader = make_loader(stage, cursor)
    iterator = iter(loader)
    info = dict(rank=acc.process_index, world_size=acc.num_processes, hostname=os.uname().nodename,
        device=str(device), tokenizer=frontend_name,
        tokenizer_device=str(next(tokenizer.parameters()).device) if tokenizer is not None else 'cached_cpu_ids',
        tokenizer_codebook_size=frontend_codebook_size,
        tokenizer_token_rate=frontend_token_rate,
        semantic_waveform_scale=getattr(frontend, 'waveform_scale', None),
        semantic_waveform_convention=getattr(frontend, 'waveform_convention', None),
        text_alignment=text_alignment,
        dsp_device=str(frontend.dsp_device), parameters=sum(p.numel() for p in bare.parameters()),
        torch_version=torch.__version__, torch_npu_version=torch_npu.__version__,
        start_update=update, audio_frames=frames, signature=sig,
        step_plan=cfg.get('step_plan'),
        stage_targets=[s[target_key] for s in cfg['stages']],
        frames_per_rank=cfg['batch']['frames_per_rank'], max_samples=cfg['batch']['max_samples'],
        exposure=exposure,
        total_memory=api.get_device_properties(device).total_memory, initialization='random CFM/DiT' if not args.resume else str(args.resume))
    (out/f'runtime_rank{acc.process_index}.json').write_text(json.dumps(info, indent=2)+'\n')
    tracker = writer = None
    if acc.is_main_process:
        (out/'resolved_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
        tracker = start_wandb(cfg, out, info, resume=bool(args.resume))
        writer = SummaryWriter(str(out/'tensorboard'), flush_secs=30)
    print('CFM_TRAINING_SETUP '+json.dumps(info), flush=True)
    print(f'CFM_DATALOADER_PREPARE_END rank={acc.process_index} stage={stage}', flush=True)
    acc.wait_for_everyone()
    def save():
        states = [None] * acc.num_processes
        state = rng_state(acc.device)
        if acc.num_processes > 1:
            torch.distributed.all_gather_object(states, state)
        else:
            states[0] = state
        if acc.is_main_process:
            payload = dict(format='dream_gsr_cfm_curriculum_v1', signature=sig, config=cfg,
                model_state_dict=bare.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                ema_model_state_dict=ema.state_dict(), update=update, audio_frames=frames,
                cursor=cursor, rng_states=states, stage=stage, world_size=acc.num_processes,
                scheduler_state_dict=dict(update=update, audio_frames=frames))
            target = out/f'model_{update}.pt'
            temp = out/f'model_{update}.pt.tmp'
            torch.save(payload, temp)
            temp.replace(target)
            link = out/'model_last.pt.tmp'
            if link.is_symlink():
                link.unlink()
            link.symlink_to(target.name)
            link.replace(out/'model_last.pt')
            (out/'latest.json').write_text(json.dumps(dict(update=update, audio_frames=frames,
                stage=stage, checkpoint=target.name))+'\n')
            print(f'CFM_CHECKPOINT update={update} frames={frames} path={target}', flush=True)
            from urgent_validation.queue import enqueue
            enqueue(target, update, 'cfm', cfg, diagnostic=bool(runtime['smoke_stage_updates'] or args.stress))
        acc.wait_for_everyone()
    last_saved = -1
    initial_update = update
    audit = dict(info, tensors={}, gradient_parameters=0)
    trace = (out/f'pairs_rank{acc.process_index}.jsonl').open('a')
    metrics = (out/'metrics.jsonl').open('a') if acc.is_main_process else None
    memlog = (out/f'memory_rank{acc.process_index}.jsonl').open('a')
    if saved_rng is not None:
        # Logging/model/worker initialization must not perturb a resumed training RNG.
        restore_rng(saved_rng, acc.device)
    try:
        model.train()
        while not training_finished(cfg, frames, update):
            if args.stop_after_updates and update >= args.stop_after_updates:
                break
            wanted_stage = selected_stage()
            if wanted_stage != stage:
                if last_saved != update:
                    save()
                    last_saved = update
                close_loader(loader, iterator)
                stage = wanted_stage
                loader = make_loader(stage, cursor)
                iterator = iter(loader)
                print(f'CFM_STAGE_SWITCH rank={acc.process_index} stage={stage} update={update} frames={frames}', flush=True)
            measure = update < initial_update + 6 or (update + 1) % runtime['memory_every'] == 0
            if measure:
                api.synchronize()
                api.reset_peak_memory_stats(device)
            start = time.perf_counter()
            pairs = next(iterator)
            data_seconds = time.perf_counter()-start
            # BigVGAN emits floor(samples / hop) frames. Enforce the bound on
            # decoded lengths before sending this batch through the NPU frontend.
            expected_padded = len(pairs) * (max(p['clean'].numel() for p in pairs) // 256)
            if expected_padded > cfg['batch']['frames_per_rank']:
                raise ValueError(f'Decoded batch exceeds padded frame budget: {expected_padded}')
            new_cursor = pairs[0]['cursor']
            assert all(p['cursor'] == new_cursor and p['metadata']['stage'] == stage for p in pairs)
            at = time.perf_counter()
            features = frontend(pairs)
            if features['inp'].shape[0] * features['inp'].shape[1] > cfg['batch']['frames_per_rank']:
                raise ValueError('Extracted Mel batch exceeds padded frame budget')
            if measure:
                api.synchronize()
            frontend_seconds = time.perf_counter()-at
            local_frames = int(features['lens'].sum())
            total_frames = int(acc.reduce(torch.tensor(local_frames, device=device, dtype=torch.int64), reduction='sum'))
            lr = learning_rate(cfg, stage, frames, update)
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            at = time.perf_counter()
            with acc.autocast():
                loss, _, prediction = model(**features)
            finite = acc.reduce(torch.isfinite(loss).int(), reduction='sum')
            if int(finite) != acc.num_processes:
                raise FloatingPointError('Nonfinite CFM loss')
            # CFM averages over valid frames; compensate DDP's unweighted rank average.
            acc.backward(loss * (local_frames * acc.num_processes / total_frames))
            grad = acc.clip_grad_norm_(model.parameters(), 1.)
            if not bool(grad.isfinite()):
                raise FloatingPointError('Nonfinite CFM gradient norm')
            if update == initial_update:
                audit['tensors'] = {k: dict(device=str(v.device), dtype=str(v.dtype), shape=list(v.shape)) for k,v in features.items()}
                if any(v.device != device for v in features.values()):
                    raise RuntimeError('Feature tensor left the NPU')
                for name, param in bare.named_parameters():
                    if param.grad is not None:
                        if param.grad.device != device or not bool(param.grad.isfinite().all()):
                            raise RuntimeError(f'Gradient placement/finite check failed: {name}')
                        audit['gradient_parameters'] += 1
                (out/f'devices_rank{acc.process_index}.json').write_text(json.dumps(audit,indent=2)+'\n')
            optimizer.step()
            if acc.optimizer_step_was_skipped:
                raise FloatingPointError('Optimizer update skipped')
            if ema is not None:
                ema.update()
            if measure:
                api.synchronize()
            compute_seconds = time.perf_counter()-at
            update += 1
            frames += total_frames
            cursor = tuple(new_cursor)
            raw_loss = float(loss.detach())
            counts = [sum(p['metadata'].get('language') == lang for p in pairs) for lang in ('en','zh')]
            dropped = mode['drop']
            values = acc.reduce(torch.tensor([raw_loss*local_frames, len(pairs), features['inp'].shape[0]*features['inp'].shape[1],
                raw_loss*local_frames*int(dropped), local_frames*int(dropped), *counts], device=device, dtype=torch.float32), reduction='sum').cpu().tolist()
            record = dict(update=update, stage=stage, loss=values[0]/total_frames, lr=lr,
                grad_norm=float(grad), valid_frames=total_frames, samples=int(values[1]),
                padded_frames=int(values[2]), padding_fraction=1-total_frames/values[2],
                audio_frames=frames, audio_hours=frames*256/24000/3600,
                seconds=time.perf_counter()-start, data_seconds=data_seconds,
                frontend_seconds=frontend_seconds, compute_seconds=compute_seconds,
                en_samples=int(values[5]), zh_samples=int(values[6]), other_samples=int(values[1]-values[5]-values[6]))
            if values[4]:
                record['fm_loss_unconditional'] = values[3]/values[4]
            if total_frames > values[4]:
                record['fm_loss_conditional'] = (values[0]-values[3])/(total_frames-values[4])
            if update <= initial_update + runtime['trace_updates']:
                for row, pair in enumerate(pairs):
                    trace.write(json.dumps(dict(update=update, rank=acc.process_index,
                        frames=int(features['lens'][row]), cursor=cursor, **pair['metadata']))+'\n')
                trace.flush()
            memory_values = None
            if measure:
                free, total = api.mem_get_info(device)
                memory = dict(update=update, stage=stage, rank=acc.process_index,
                    peak_allocated_bytes=api.max_memory_allocated(device), peak_reserved_bytes=api.max_memory_reserved(device),
                    free_bytes=free, total_bytes=total, batch=len(pairs), max_frames=features['inp'].shape[1])
                memlog.write(json.dumps(memory)+'\n')
                memlog.flush()
                memory_values = acc.gather(torch.tensor([[memory['peak_allocated_bytes']/2**30,
                    memory['peak_reserved_bytes']/2**30, free/2**30]], device=device)).cpu().tolist()
            if acc.is_main_process:
                metrics.write(json.dumps(record)+'\n')
                metrics.flush()
                if update <= initial_update+6 or update % runtime['log_every'] == 0:
                    print('CFM_STEP '+json.dumps(record), flush=True)
                log = {f'train/{k}': v for k,v in record.items()}
                log.update(update=update, **{'train/cfm_loss':record['loss'], f'stage{stage}/cfm_loss':record['loss']})
                log['train/frames_per_second'] = total_frames/record['seconds']
                if memory_values:
                    for rank, row in enumerate(memory_values):
                        for key,value in zip(('allocated_gib','reserved_gib','free_gib'),row):
                            log[f'memory/rank{rank}/{key}'] = value
                if tracker:
                    tracker.log(log, step=update)
                if update == 1 or update % runtime.get('tensorboard_every', 1) == 0:
                    for key,value in log.items():
                        writer.add_scalar(key, value, update)
            del features, loss, prediction, pairs
            from urgent_validation.queue import due as urgent_validation_due
            if update % runtime['save_every'] == 0 or urgent_validation_due(
                    update, diagnostic=bool(runtime['smoke_stage_updates'] or args.stress)):
                save()
                last_saved = update
        if last_saved != update:
            save()
        print(f'CFM_COMPLETE rank={acc.process_index} update={update} frames={frames}', flush=True)
    finally:
        try:
            close_loader(loader, iterator)
        finally:
            trace.close()
            memlog.close()
            if metrics:
                metrics.close()
            if writer:
                writer.close()
            if tracker:
                tracker.finish()
    acc.end_training()


if __name__ == '__main__':
    main()
