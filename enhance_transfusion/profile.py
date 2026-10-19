"""Synchronized real-weight/real-audio profiling, isolated from production training."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from .config import load_config
from .runtime import setup_runtime


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values)-1, int((len(values)-1) * p))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--durations', type=float, nargs='+', default=[2, 5, 10])
    p.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 2])
    p.add_argument('--modes', nargs='+', choices=['gt', 'predicted', 'drop', 'mixed'], default=['gt', 'predicted', 'drop', 'mixed'])
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--iterations', type=int, default=10)
    p.add_argument('--cpu-threads', type=int)
    p.add_argument('--checkpoint')
    p.add_argument('--trace', action='store_true', help='Collect one NPU operator trace after the benchmark')
    args = p.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        p.error('iterations must be positive and warmup nonnegative')
    cfg = load_config(args.config)
    if args.cpu_threads:
        cfg['runtime']['cpu_threads'] = args.cpu_threads
    setup_runtime(cfg['runtime']['cpu_threads'])
    from accelerate import Accelerator
    from .data import Frontend, fixture_batches
    from .model import build_model
    from .runtime import (seed_all, make_optimizer, Timer, sync, device_audit, metric_record,
                          load_checkpoint, set_learning_rates, canonical_device)
    acc = Accelerator(mixed_precision=cfg['optim']['mixed_precision'])
    if acc.device.type != 'npu':
        raise RuntimeError('This acceptance profiler requires an allocated Ascend NPU')
    seed_all(cfg['seed'])
    model = build_model(cfg, acc.device)
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model)
    optimizer = make_optimizer(model, cfg['optim'])
    model, optimizer = acc.prepare(model, optimizer)
    seed_all(cfg['seed'] + acc.process_index)
    bare = acc.unwrap_model(model)
    frontend = Frontend(cfg, acc.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    timer = Timer(acc.device)
    timer.wrap(bare, 'encode_condition', 'condition_s')
    timer.wrap(bare.condition_encoder, '_extract_features', 'whisper_encoder_s')
    semantic_method = 'dlm' if cfg['model'].get('semantic_architecture', 'qwen') == 'dream7b' else 'ntp'
    timer.wrap(bare, semantic_method, 'dlm_s' if semantic_method == 'dlm' else 'ntp_s')
    timer.wrap(bare, 'generate', 'ar_generation_s')
    timer.wrap(bare, 'velocity', 'fm_forward_s')
    timer.wrap(frontend.s3, 'quantize', 's3_encoder_s')
    timer.wrap(frontend.mel, 'forward', 'bigvgan_dsp_s')
    timer.wrap(frontend, 'whisper_mel', 'whisper_dsp_s')
    timer.wrap(frontend, 'transfer', 'host_to_device_s')
    audit = device_audit(bare, frontend, acc.device)
    records = []
    update = 0
    audit_hooks = []
    actual_inputs = {}
    def record_input(name):
        def hook(module, inputs):
            actual_inputs[name] = {'device': str(inputs[0].device), 'dtype': str(inputs[0].dtype),
                                   'shape': list(inputs[0].shape)}
            if inputs[0].device != canonical_device(acc.device):
                raise RuntimeError(f'{name} actually received CPU input')
        return hook
    audit_hooks.append(bare.condition_encoder.whisper.conv1.register_forward_pre_hook(record_input('whisper_conv1')))
    audit_hooks.append(bare.semantic.layers[0].input_layernorm.register_forward_pre_hook(record_input('semantic_layer0')))
    audit_hooks.append(bare.acoustic.layers[0].input_layernorm.register_forward_pre_hook(record_input('acoustic_layer0')))
    for batch_size in args.batch_sizes:
        fixtures = fixture_batches(cfg, durations=args.durations, count=batch_size)
        for duration, raw in zip(args.durations, fixtures):
            for mode in args.modes:
                for iteration in range(args.warmup + args.iterations):
                    timer.values.clear()
                    torch.npu.reset_peak_memory_stats(acc.device)
                    sync(acc.device)
                    begin = time.perf_counter()
                    with timer.measure('frontend_s'):
                        batch = frontend(raw)
                    forced = None if mode == 'mixed' else torch.full((batch_size,), ['gt', 'predicted', 'drop'].index(mode), device=acc.device)
                    set_learning_rates(optimizer, cfg['optim'], update)
                    with timer.measure('forward_total_s'), acc.autocast():
                        loss, metrics = model(batch, forced_modes=forced,
                            p_pred=cfg['conditioning']['pred_condition_prob'], p_drop=cfg['conditioning']['cond_drop_prob'])
                    with timer.measure('backward_s'):
                        acc.backward(loss)
                    if update == 0:
                        # Audit outside benchmark measurement; the first warmup absorbs its cost.
                        device_audit(bare, frontend, acc.device, require_grad=True)
                    with timer.measure('optimizer_s'):
                        norm = acc.clip_grad_norm_(model.parameters(), cfg['optim']['max_grad_norm'])
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    sync(acc.device)
                    elapsed = time.perf_counter() - begin
                    if not bool(loss.isfinite()) or not bool(norm.isfinite()):
                        raise FloatingPointError('Profile found nonfinite loss/gradient')
                    record = {'rank': acc.process_index, 'world_size': acc.num_processes, 'batch': batch_size,
                        'seconds': duration, 'mode': mode, 'iteration': iteration - args.warmup,
                        'total_s': elapsed, 'audio_seconds_per_s': duration * batch_size / elapsed,
                        'peak_memory_gib': torch.npu.max_memory_allocated(acc.device) / 2**30,
                        'allocated_memory_gib': torch.npu.memory_allocated(acc.device) / 2**30,
                        **dict(timer.values), **metric_record(metrics)}
                    if record.get('ar_generation_s', 0) > 0:
                        record['ar_tokens_per_s'] = record['generated_tokens'] / record['ar_generation_s']
                    if iteration >= args.warmup:
                        records.append(record)
                    with (out / f'timing_rank{acc.process_index}.jsonl').open('a') as handle:
                        handle.write(json.dumps(record) + '\n')
                    print('TF_PROFILE ' + json.dumps(record), flush=True)
                    update += 1
    if args.trace:
        import torch_npu
        activities = [torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU]
        with torch_npu.profiler.profile(activities=activities,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out / f'trace_rank{acc.process_index}')),
                schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
                record_shapes=True, profile_memory=True) as prof:
            for _ in range(2):
                traced_batch = frontend(raw)
                with acc.autocast():
                    loss, _ = model(traced_batch, forced_modes=torch.zeros(batch_size, device=acc.device, dtype=torch.long))
                acc.backward(loss)
                optimizer.zero_grad(set_to_none=True)
                prof.step()
    summaries = []
    for batch_size in args.batch_sizes:
        for duration in args.durations:
            for mode in args.modes:
                selected = [x for x in records if (x['batch'], x['seconds'], x['mode']) == (batch_size, duration, mode)]
                times = [x['total_s'] for x in selected]
                summaries.append({'batch': batch_size, 'seconds': duration, 'mode': mode,
                    'p50_s': statistics.median(times), 'p90_s': percentile(times, .9),
                    'audio_seconds_per_s': batch_size * duration / statistics.median(times),
                    'peak_memory_gib': max(x['peak_memory_gib'] for x in selected),
                    'stage_mean_s': {key: statistics.mean(x.get(key, 0) for x in selected)
                                     for key in sorted({k for row in records for k in row if k.endswith('_s')
                                                        and k not in ('total_s', 'audio_seconds_per_s', 'ar_tokens_per_s')})},
                    'generated_tokens_mean': statistics.mean(x['generated_tokens'] for x in selected)})
    (out / f'summary_rank{acc.process_index}.json').write_text(json.dumps({'config': cfg, 'args': vars(args),
        'device_audit': audit, 'actual_inputs': actual_inputs, 'frontend': frontend.last_devices,
        'summaries': summaries, 'fixture_sources': [x['sources'] for x in fixtures]}, indent=2) + '\n')
    for hook in audit_hooks:
        hook.remove()
    print(f'TF_PROFILE_COMPLETE rank={acc.process_index}', flush=True)
    acc.end_training()


if __name__ == '__main__':
    main()
