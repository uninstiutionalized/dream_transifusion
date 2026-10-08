#!/usr/bin/env python3
"""Profile real Transfusion training phases without writing model checkpoints.

Run under torchrun for NCCL-inclusive backward timing. Each case reuses the
same real recordings so audio loading is separated from model computation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--iterations', type=int, default=3)
    p.add_argument('--operators', action='store_true')
    p.add_argument('--compare-kernels', action='store_true',
                   help='Same 40x10s workload: SDPA, FlashAttention, Flash + fused ops, SDPA repeat')
    p.add_argument('--case-batch', type=int, default=40,
                   help='Per-GPU count for --compare-kernels; keep 40 for the reference workload')
    args = p.parse_args()
    if not 1 <= args.case_batch <= 40 or args.warmup < 1 or args.iterations < 1:
        p.error('case-batch must be 1..40 and warmup/iterations positive')
    import torch
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs
    from enhance_transfusion.config import load_config
    from enhance_transfusion.data import Frontend, create_loader
    from enhance_transfusion.model import build_model
    from enhance_transfusion.runtime import setup_runtime, seed_all, make_optimizer, set_learning_rates, sync
    cfg = load_config(args.config)
    setup_runtime(cfg['runtime']['cpu_threads'])
    acc = Accelerator(mixed_precision=cfg['optim']['mixed_precision'],
        kwargs_handlers=[DistributedDataParallelKwargs(broadcast_buffers=False, gradient_as_bucket_view=True)])
    if acc.device.type != 'cuda':
        raise ValueError('CUDA profiling requires an allocated GPU')
    cfg['batch']['reference_world_size'] = acc.num_processes
    seed_all(cfg['seed'])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print('PROFILE_SETUP ' + json.dumps(dict(rank=acc.process_index, world=acc.num_processes,
        config=cfg, compare_kernels=args.compare_kernels, gradient_as_bucket_view=True)), flush=True)
    if (out / f'phases_rank{acc.process_index}.jsonl').exists():
        raise FileExistsError('Use a fresh output directory; never append unrelated profiling runs')
    loader = create_loader(cfg, num_processes=acc.num_processes, rank=acc.process_index)
    iterator = iter(loader)
    raw = next(iterator)
    if len(raw) < 40 or any(r['clean'].numel() < 240000 for r in raw[:40]):
        raise ValueError('Use the seed-666 first batch (40 examples of 10 seconds) for comparable profiling')
    loader.batch_sampler.close()
    for _ in iterator:
        pass
    if hasattr(iterator, '_shutdown_workers'):
        iterator._shutdown_workers()
    model = build_model(cfg, acc.device)
    optimizer = make_optimizer(model, cfg['optim'])
    model, optimizer = acc.prepare(model, optimizer)
    bare = acc.unwrap_model(model)
    frontend = Frontend(cfg, acc.device)
    seed_all(cfg['seed'] + acc.process_index)
    phases = {}
    hooks = []

    @contextmanager
    def measure(name):
        sync(acc.device)
        started = time.perf_counter()
        with torch.profiler.record_function(name):
            yield
        sync(acc.device)
        phases[name] = phases.get(name, 0.) + time.perf_counter() - started

    def wrap(obj, name, label):
        original = getattr(obj, name)
        def measured(*a, **kw):
            with measure(label):
                return original(*a, **kw)
        setattr(obj, name, measured)
        hooks.append((obj, name, original))

    wrap(bare, 'encode_condition', 'condition')
    wrap(bare.condition_encoder, '_extract_features', 'whisper')
    wrap(bare, 'ntp', 'ntp')
    wrap(bare, 'velocity', 'flow_forward')
    wrap(frontend.s3, 'quantize', 's3')
    records = []
    cases = [('40x10s_prefix', 40, 10, True), ('16x6s_prefix', 16, 6, True),
             ('40x10s_without_noisy_prefix', 40, 10, False)]
    if args.compare_kernels:
        cases = [(name, args.case_batch, 10, True) for name in
                 ('sdpa_eager', 'flash_eager', 'flash_fused', 'sdpa_eager_repeat')]
    print('PROFILE_CASES ' + json.dumps(cases), flush=True)
    update = 0

    def step(rows):
        phases.clear()
        optimizer.zero_grad(set_to_none=True)
        set_learning_rates(optimizer, cfg['optim'], update)
        with measure('total'):
            with measure('frontend'):
                data = frontend(rows)
            with measure('forward'), acc.autocast():
                loss, metrics = model(data, p_pred=0., p_drop=.2)
            with measure('backward'):
                acc.backward(loss)
            with measure('optimizer'):
                norm = acc.clip_grad_norm_(model.parameters(), cfg['optim']['max_grad_norm'])
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        if not bool(loss.isfinite() & norm.isfinite()):
            raise FloatingPointError('Nonfinite loss/gradient')
        return dict(loss=float(loss.detach()), grad_norm=float(norm),
            sizes=dict(whisper=data['whisper_lengths'], s3=data['code_lengths'].tolist(),
                       mel=data['mel_lengths'].tolist()),
            phases=dict(phases), peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)

    for case, count, seconds, noisy_prefix in cases:
        if args.compare_kernels:
            bare.configure_kernels('flash' if case.startswith('flash') else 'sdpa', case == 'flash_fused')
            seed_all(cfg['seed'] + acc.process_index)
        bare.use_noisy_mel = noisy_prefix
        rows = [dict(row, clean=row['clean'][:seconds*24000],
                     degraded=row['degraded'][:seconds*24000]) for row in raw[:count]]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for iteration in range(args.warmup + args.iterations):
            acc.wait_for_everyone()
            record = dict(case=case, iteration=iteration, measured=iteration >= args.warmup,
                rank=acc.process_index, batch=count, duration=seconds, **step(rows))
            records.append(record)
            with (out/f'phases_rank{acc.process_index}.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')
            print('PROFILE_STEP '+json.dumps({k:v for k,v in record.items() if k!='sizes'}),flush=True)
            update += 1
        if args.operators and (case == cases[0][0] or case == 'flash_fused'):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as profile:
                step(rows)
            events=[]
            for event in profile.key_averages():
                events.append(dict(name=event.key, count=event.count,
                    self_cpu_ms=event.self_cpu_time_total/1000,
                    self_cuda_ms=event.self_device_time_total/1000,
                    total_cuda_ms=event.device_time_total/1000))
            suffix = f'_{case}' if args.compare_kernels else ''
            (out/f'operators{suffix}_rank{acc.process_index}.json').write_text(json.dumps(
                sorted(events,key=lambda x:x['self_cuda_ms'],reverse=True),indent=2)+'\n')
            (out/f'operators{suffix}_rank{acc.process_index}.txt').write_text(
                profile.key_averages().table(sort_by='self_cuda_time_total',row_limit=45))
            print(f'PROFILE_OPERATORS_COMPLETE rank={acc.process_index}',flush=True)
            update += 1
    summaries = []
    for case, count, seconds, prefix in cases:
        selected=[r for r in records if r['case']==case and r['measured']]
        summaries.append(dict(case=case, batch=count, seconds=seconds, noisy_prefix=prefix,
            phase_mean_s={k:statistics.mean(r['phases'][k] for r in selected) for k in selected[0]['phases']},
            peak_allocated_gib=max(r['peak_allocated_gib'] for r in selected)))
    (out/f'summary_rank{acc.process_index}.json').write_text(json.dumps(dict(config=cfg,
        rank=acc.process_index,world=acc.num_processes,summaries=summaries,
        frontend_devices=frontend.last_devices),indent=2)+'\n')
    for obj,name,original in hooks:
        setattr(obj,name,original)
    acc.wait_for_everyone()
    print(f'PROFILE_COMPLETE rank={acc.process_index}',flush=True)
    acc.end_training()


if __name__ == '__main__':
    main()
