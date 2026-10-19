"""A800-style matched Ascend A/B: kernels, then spectral DSP, then baseline repeat.

Use accelerate launch for a single-node multi-NPU comparison. Each rank runs
one B40/10s batch per update with no accumulation, no checkpoint writes.
"""
import argparse
import copy
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=str(ROOT/'configs/transfusion/qwen3_06b_prefix_10s_stage1.yaml'))
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--iterations', type=int, default=5)
    p.add_argument('--cases', nargs='+', default=['baseline', 'fast_ops', 'fast_all', 'baseline_repeat'],
                   choices=['baseline', 'fast_ops', 'fast_all', 'baseline_npu', 'baseline_repeat'])
    p.add_argument('--trace', action='store_true')
    p.add_argument('--trace-case', default='fast_all',
                   choices=['baseline', 'fast_ops', 'fast_all', 'baseline_npu', 'baseline_repeat'],
                   help='Case to profile when --trace is enabled')
    p.add_argument('--force-fixed-fixture', action='store_true',
                   help='Pad/crop the first 40 decoded rows to 10 s for isolated shape timing')
    args = p.parse_args()
    from enhance_transfusion.config import load_config
    from enhance_transfusion.runtime import setup_runtime, seed_all, make_optimizer, set_learning_rates, device_audit, Timer, sync
    cfg = load_config(args.config)
    setup_runtime(4)
    import torch
    import torch_npu
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs
    from enhance_transfusion.model import build_model
    from enhance_transfusion.data import Frontend, create_loader
    acc = Accelerator(mixed_precision='bf16', kwargs_handlers=[DistributedDataParallelKwargs(
        broadcast_buffers=False, gradient_as_bucket_view=True)])
    if acc.device.type != 'npu':
        raise RuntimeError('Allocate an Ascend device')
    if acc.num_processes > 1 and int(os.environ.get('LOCAL_WORLD_SIZE', '1')) != acc.num_processes:
        raise ValueError('Single-node only')
    # Preserve the production sampler's reference sharding, so diagnostics
    # use the same first B40/10s fixture regardless of allocated NPU count.
    reference_world = int(cfg['batch']['reference_world_size'])
    if acc.num_processes > reference_world:
        raise ValueError('Diagnostic world exceeds the reference sampler world')
    cfg['data']['num_workers'] = 0
    cfg['data']['spectral_device'] = 'cpu'
    cfg['model']['a800_fast_path'] = False
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    step_file = out/f'steps_rank{acc.process_index}.jsonl'
    if step_file.exists():
        raise FileExistsError('Use a fresh output directory')
    if acc.is_main_process:
        (out/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
        (out/'args.json').write_text(json.dumps(vars(args), default=str, indent=2)+'\n')
        (out/'source_sha256.json').write_text(json.dumps({str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted((ROOT/'enhance_transfusion').glob('*.py'))}, indent=2)+'\n')
    seed_all(cfg['seed'])
    # Replay reference rank 0 on every diagnostic rank for identical B40/10s
    # compute shapes. Production training still uses distinct sampler ranks.
    loader = create_loader(cfg, num_processes=reference_world, rank=0)
    raw = next(iter(loader))
    loader.batch_sampler.close()
    if len(raw) != 40 or any(r['clean'].numel() != 240000 for r in raw):
        if not args.force_fixed_fixture:
            raise ValueError('This comparison requires the first B40/10s batch')
        if len(raw) < 40:
            raise ValueError('Fixed-fixture timing needs at least 40 decoded rows')
        import torch.nn.functional as F
        raw = raw[:40]
        for row in raw:
            for key in ('clean', 'degraded'):
                value = row[key].flatten()
                if value.numel() < 240000:
                    value = F.pad(value, (0, 240000 - value.numel()))
                row[key] = value[:240000]
        if acc.is_main_process:
            print('FAST_FIXED_FIXTURE source_batch_shape_adjusted', flush=True)
    (out/f'input_rank{acc.process_index}.json').write_text(json.dumps([
        dict(length=r['clean'].numel(), metadata=r.get('metadata'),
             clean_sha256=hashlib.sha256(r['clean'].numpy().tobytes()).hexdigest()) for r in raw], default=str, indent=2)+'\n')
    model = build_model(cfg, acc.device)
    optimizer = make_optimizer(model, cfg['optim'])
    model, optimizer = acc.prepare(model, optimizer)
    bare = acc.unwrap_model(model)
    cpu_frontend = Frontend(cfg, acc.device)
    fast_cfg = copy.deepcopy(cfg)
    fast_cfg['data']['spectral_device'] = 'npu'
    npu_frontend = Frontend(fast_cfg, acc.device, targets=False)
    npu_frontend.s3 = cpu_frontend.s3
    # Real-recording parity, outside the timed region. Discrete S3 label
    # differences are recorded separately from continuous feature tolerances.
    with acc.autocast():
        reference, actual = cpu_frontend(raw), npu_frontend(raw)
    parity = {}
    for name in ('whisper_mel', 'clean_mel', 'noisy_mel'):
        delta = (reference[name] - actual[name]).abs()
        parity[name] = dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                            device=str(actual[name].device), dtype=str(actual[name].dtype))
        torch.testing.assert_close(actual[name], reference[name], atol=2e-3, rtol=2e-4)
    for name in ('mel_lengths', 'code_lengths'):
        torch.testing.assert_close(actual[name], reference[name], rtol=0, atol=0)
    valid = torch.arange(actual['codes'].shape[1], device=acc.device)[None] < actual['code_lengths'][:, None]
    parity['s3_codes'] = dict(compared=int(valid.sum()),
                             differences=int(((actual['codes'] != reference['codes']) & valid).sum()))
    (out/f'frontend_parity_rank{acc.process_index}.json').write_text(json.dumps(parity, indent=2)+'\n')
    del actual, reference, delta, valid
    observed = {}
    def observe(name):
        def hook(module, inputs):
            value = inputs[0]
            if value.device != acc.device:
                raise RuntimeError(f'{name} input misplaced: {value.device}')
            observed.setdefault(name, dict(device=str(value.device), dtype=str(value.dtype), shape=list(value.shape)))
        return hook
    hooks = [module.register_forward_pre_hook(observe(name)) for name, module in (
        ('whisper', bare.condition_encoder.whisper.conv1),
        ('condition_projector', bare.condition_encoder.projector),
        ('semantic', bare.semantic.layers[0].input_layernorm),
        ('acoustic', bare.acoustic.layers[0].input_layernorm))]
    timer = Timer(acc.device)
    semantic_method = 'dlm' if cfg['model'].get('semantic_architecture', 'qwen') == 'dream7b' else 'ntp'
    semantic_label = 'dlm_s' if semantic_method == 'dlm' else 'ntp_s'
    originals = []
    for obj, method, name in ((bare, 'encode_condition', 'condition_s'),
                              (bare, semantic_method, semantic_label), (bare, 'velocity', 'fm_forward_s')):
        fn = getattr(obj, method)
        def wrapped(*a, _fn=fn, _name=name, **kw):
            with timer.measure(_name):
                return _fn(*a, **kw)
        originals.append((obj, method, fn))
        setattr(obj, method, wrapped)
    records = []
    update = 0
    for case in args.cases:
        bare.configure_fast_path(case.startswith('fast'))
        frontend = npu_frontend if case in ('fast_all', 'baseline_npu') else cpu_frontend
        seed_all(cfg['seed'] + acc.process_index)
        for i in range(args.warmup + args.iterations):
            timer.values.clear()
            optimizer.zero_grad(set_to_none=True)
            set_learning_rates(optimizer, cfg['optim'], update)
            acc.wait_for_everyone()
            torch.npu.reset_peak_memory_stats()
            with timer.measure('total_s'):
                with timer.measure('frontend_s'), acc.autocast():
                    batch = frontend(raw)
                with timer.measure('forward_s'), acc.autocast():
                    loss, metrics = model(batch, p_pred=0., p_drop=.2)
                with timer.measure('backward_s'):
                    acc.backward(loss)
                with timer.measure('optimizer_s'):
                    norm = acc.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
            if not bool(loss.isfinite() & norm.isfinite()):
                raise FloatingPointError('Nonfinite loss or gradient')
            row = dict(case=case, iteration=i, measured=i>=args.warmup,
                       rank=acc.process_index, world=acc.num_processes, batch=40,
                       fixture_reference_rank=0,
                       audio_seconds=batch['audio_seconds'], accumulation=1, times=dict(timer.values),
                       loss=float(loss.detach()), grad_norm=float(norm),
                       ntp_loss=float(metrics['ntp_loss']), fm_loss=float(metrics['fm_loss']),
                       mel_lengths=batch['mel_lengths'].tolist(), code_lengths=batch['code_lengths'].tolist(),
                       modes=metrics['modes'].tolist(),
                       peak_allocated_gib=torch.npu.max_memory_allocated()/2**30,
                       peak_reserved_gib=torch.npu.max_memory_reserved()/2**30)
            records.append(row)
            with step_file.open('a') as f:
                f.write(json.dumps(row)+'\n')
            print('FAST_STEP '+json.dumps({k:v for k,v in row.items() if k not in ('mel_lengths','code_lengths','modes')}),flush=True)
            if i == args.warmup:
                audit = device_audit(bare, frontend, acc.device, require_grad=True)
                audit['actual_inputs'] = dict(observed)
                grads = [p.grad for p in bare.parameters() if p.requires_grad]
                audit['gradient_bucket_views'] = dict(total=len(grads), views=sum(g._base is not None for g in grads))
                if acc.num_processes > 1 and audit['gradient_bucket_views']['views'] != len(grads):
                    raise RuntimeError('DDP gradients are not using bucket views')
                (out/f'devices_{case}_rank{acc.process_index}.json').write_text(json.dumps(audit, indent=2)+'\n')
            del batch, loss, metrics
            update += 1
        if args.trace and case == args.trace_case:
            # Profiling is outside timed samples. Restore unsynchronized methods
            # so the trace reflects kernel overlap rather than Timer barriers.
            for obj, method, fn in originals:
                setattr(obj, method, fn)
            context = torch_npu.profiler.profile(
                    activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                    schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out/f'trace_rank{acc.process_index}')),
                    record_shapes=True) if acc.is_main_process else nullcontext()
            with context as prof:
                for _ in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    with acc.autocast():
                        batch = frontend(raw)
                        loss, _ = model(batch, p_pred=0., p_drop=.2)
                    acc.backward(loss)
                    optimizer.step()
                    sync(acc.device)
                    del batch, loss
                    if prof is not None:
                        prof.step()
            # Per-phase labels are restored for a following baseline repeat.
            for obj, method, fn in originals:
                name = {'encode_condition':'condition_s', semantic_method: semantic_label,
                        'velocity':'fm_forward_s'}[method]
                def wrapped(*a, _fn=fn, _name=name, **kw):
                    with timer.measure(_name):
                        return _fn(*a, **kw)
                setattr(obj, method, wrapped)
    summaries = []
    for case in args.cases:
        rows = [r for r in records if r['case']==case and r['measured']]
        summaries.append(dict(case=case, times={k:statistics.mean(r['times'][k] for r in rows) for k in rows[0]['times']},
                              peak_allocated_gib=max(r['peak_allocated_gib'] for r in rows),
                              peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows)))
    (out/f'summary_rank{acc.process_index}.json').write_text(json.dumps(summaries, indent=2)+'\n')
    print('FAST_COMPLETE '+json.dumps(summaries), flush=True)
    for hook in hooks:
        hook.remove()
    acc.wait_for_everyone()
    acc.end_training()


if __name__ == '__main__':
    main()
