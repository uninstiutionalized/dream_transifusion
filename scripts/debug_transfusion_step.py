#!/usr/bin/env python3
"""Isolated, synchronized no-accumulation diagnosis using production weights/data.

No training checkpoints are read or changed. Every case executes exactly one
forward/backward/optimizer update per measurement.
"""
import argparse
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
    p.add_argument('--batch-sizes', type=int, nargs='+', default=[2, 8, 11, 24, 45, 90])
    p.add_argument('--fixture-seconds', type=float, default=0.)
    p.add_argument('--draw', type=int, default=0)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--iterations', type=int, default=3)
    p.add_argument('--semantic-mode', choices=['full','lora'], default='full')
    p.add_argument('--cached-whisper', action='store_true', help='Isolate repeated frozen Whisper cost')
    p.add_argument('--trace', action='store_true', help='Trace an additional full step after timings')
    args = p.parse_args()
    from enhance_transfusion.config import load_config
    from enhance_transfusion.runtime import setup_runtime
    cfg = load_config(args.config)
    cfg['model']['semantic_mode'] = args.semantic_mode
    setup_runtime(4)
    import torch
    from enhance_transfusion.model import build_model
    from enhance_transfusion.data import Frontend, create_loader, fixture_batches
    from enhance_transfusion.runtime import (Timer, seed_all, make_optimizer, set_learning_rates,
                                            sync, device_audit)
    device = torch.device('npu:0')
    torch.npu.set_device(device)
    seed_all(cfg['seed'])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    (args.output/'args.json').write_text(json.dumps(vars(args), default=str, indent=2)+'\n')
    model = build_model(cfg, device).train()
    optimizer = make_optimizer(model, cfg['optim'])
    frontend = Frontend(cfg, device)
    (args.output/'devices.json').write_text(json.dumps(device_audit(model, frontend, device), indent=2)+'\n')
    (args.output/'allocator.json').write_text(json.dumps({
        'PYTORCH_NPU_ALLOC_CONF': os.environ.get('PYTORCH_NPU_ALLOC_CONF')}, indent=2)+'\n')
    if args.fixture_seconds:
        fixture = fixture_batches(cfg, durations=(args.fixture_seconds,), count=max(args.batch_sizes))[0]
        raw = [dict(clean=a, degraded=b) for a,b in zip(fixture['clean'],fixture['degraded'])]
    else:
        # One original configured reference-rank batch, not the two accumulated
        # batches mapped to a physical rank in the current four-NPU training run.
        cfg['data']['num_workers'] = 0
        loader = create_loader(cfg, num_processes=8, rank=0)
        it = iter(loader)
        for _ in range(args.draw+1):
            raw = next(it)
        loader.batch_sampler.close()
    torch.npu.synchronize()
    print('DEBUG_DATA '+json.dumps(dict(samples=len(raw), max_seconds=max(x['clean'].numel() for x in raw)/24000,
        audio_seconds=sum(x['clean'].numel() for x in raw)/24000)), flush=True)
    timer = Timer(device)
    counts = {}
    originals = []
    semantic_method = 'dlm' if cfg['model'].get('semantic_architecture', 'qwen') == 'dream7b' else 'ntp'
    semantic_label = 'dlm_s' if semantic_method == 'dlm' else 'ntp_s'
    for obj, method, label in (
        (model, 'encode_condition', 'condition_s'),
        (model.condition_encoder, '_extract_features', 'whisper_s'),
        (model, semantic_method, semantic_label), (model, 'velocity', 'fm_forward_s'),
        (frontend.s3, 'quantize', 's3_s'), (frontend.mel, 'forward', 'mel_dsp_s'),
        (frontend, 'whisper_mel', 'whisper_dsp_s'), (frontend, 'transfer', 'h2d_s')):
        original = getattr(obj, method)
        originals.append((obj, method, original))
        def wrap(fn=original, name=label):
            def call(*a, **kw):
                counts[name] = counts.get(name, 0)+1
                with timer.measure(name):
                    return fn(*a, **kw)
            return call
        setattr(obj, method, wrap())
    records = []
    step = 0
    for requested in args.batch_sizes:
        selected = raw[:requested] if requested else raw
        if requested > len(raw):
            continue
        size = len(selected)
        ranges = [(0, size)]
        if args.cached_whisper:
            cache = {}
            original_extract = model.condition_encoder._extract_features
            def cached_extract(mel):
                key = (tuple(mel.shape), float(mel.float().sum().cpu()))
                if key not in cache:
                    cache[key] = original_extract(mel)
                return cache[key]
            model.condition_encoder._extract_features = cached_extract
        try:
            for iteration in range(args.warmup+args.iterations):
                timer.values.clear()
                counts.clear()
                optimizer.zero_grad(set_to_none=True)
                torch.npu.reset_peak_memory_stats()
                sync(device)
                begin = time.perf_counter()
                set_learning_rates(optimizer, cfg['optim'], step)
                for left,right in ranges:
                    with timer.measure('frontend_s'), torch.autocast('npu', dtype=torch.bfloat16):
                        features = frontend(selected[left:right])
                    with timer.measure('forward_s'), torch.autocast('npu', dtype=torch.bfloat16):
                        loss, metrics = model(features, p_pred=0., p_drop=.2)
                    with timer.measure('backward_s'):
                        (loss*((right-left)/size)).backward()
                    if not bool(loss.isfinite()):
                        raise FloatingPointError('nonfinite loss')
                    del features, metrics, loss
                with timer.measure('clip_s'):
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                with timer.measure('optimizer_s'):
                    optimizer.step()
                sync(device)
                record = dict(status='ok', batch=size, iteration=iteration, warmup=iteration<args.warmup,
                    microbatches=len(ranges), total_s=time.perf_counter()-begin,
                    audio_seconds=sum(x['clean'].numel() for x in selected)/24000,
                    max_seconds=max(x['clean'].numel() for x in selected)/24000,
                    grad_norm=float(norm), peak_allocated_gib=torch.npu.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.npu.max_memory_reserved()/2**30,
                    times=dict(timer.values), calls=dict(counts))
                records.append(record)
                with (args.output/'steps.jsonl').open('a') as handle:
                    handle.write(json.dumps(record)+'\n')
                print('DEBUG_STEP '+json.dumps(record), flush=True)
                step += 1
        except RuntimeError as error:
            # torch_npu 2.6 raises RuntimeError, and has no npu.OutOfMemoryError.
            # Preserve unrelated failures rather than mislabelling them as OOM.
            if 'NPU out of memory' not in str(error):
                raise
            record = dict(status='oom', batch=size, iteration=iteration,
                microbatches=len(ranges), message=str(error),
                peak_allocated_gib=torch.npu.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.npu.max_memory_reserved()/2**30,
                completed_times=dict(timer.values))
            records.append(record)
            with (args.output/'steps.jsonl').open('a') as handle:
                handle.write(json.dumps(record)+'\n')
            print('DEBUG_OOM '+json.dumps(record), flush=True)
            break
        finally:
            if args.cached_whisper:
                model.condition_encoder._extract_features = original_extract
                cache.clear()
    summaries = []
    for size in sorted({r['batch'] for r in records}):
        rows = [r for r in records if r['batch']==size and r['status']=='ok' and not r['warmup']]
        if rows:
            summaries.append(dict(batch=size, measurements=len(rows), microbatches=rows[0]['microbatches'],
                median_s=statistics.median(r['total_s'] for r in rows),
                mean_s=statistics.mean(r['total_s'] for r in rows), audio_seconds=rows[0]['audio_seconds'],
                peak_allocated_gib=max(r['peak_allocated_gib'] for r in rows),
                mean_times={k:statistics.mean(r['times'].get(k,0) for r in rows) for k in rows[0]['times']},
                mean_calls={k:statistics.mean(r['calls'].get(k,0) for r in rows) for k in rows[0]['calls']}))
    (args.output/'summary.json').write_text(json.dumps(summaries, indent=2)+'\n')
    if all(r['status']=='ok' for r in records):
        (args.output/'devices.json').write_text(json.dumps(device_audit(model, frontend, device), indent=2)+'\n')
    print('DEBUG_COMPLETE '+json.dumps(summaries), flush=True)
    if args.trace and all(r['status']=='ok' for r in records):
        # Restore unsynchronized methods: per-operator timing barriers would
        # distort the host/device overlap we want to observe in this trace.
        for obj, method, original in originals:
            setattr(obj, method, original)
        import torch_npu
        from torch.profiler import record_function
        layer_calls = {'semantic': 0, 'acoustic': 0}
        for branch_name in layer_calls:
            for layer in getattr(model, branch_name).layers:
                original = layer.forward
                def labelled(*a, _fn=original, _name=branch_name, **kw):
                    layer_calls[_name] += 1
                    with record_function('TF_LAYER_' + _name):
                        return _fn(*a, **kw)
                layer.forward = labelled
        with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU,
                            torch_npu.profiler.ProfilerActivity.NPU],
                schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(args.output/'trace')),
                record_shapes=True, profile_memory=False) as prof:
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                layer_calls.update(semantic=0, acoustic=0)
                with record_function('TF_FRONTEND'), torch.autocast('npu', dtype=torch.bfloat16):
                    features = frontend(selected)
                with record_function('TF_FORWARD'), torch.autocast('npu', dtype=torch.bfloat16):
                    loss, metrics = model(features, p_pred=0., p_drop=.2)
                forward_calls = dict(layer_calls)
                with record_function('TF_BACKWARD'):
                    loss.backward()
                with record_function('TF_OPTIMIZER'):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                sync(device)
                print('DEBUG_LAYER_CALLS '+json.dumps(dict(forward=forward_calls,
                    total=dict(layer_calls))), flush=True)
                del features, loss, metrics
                prof.step()
        (args.output/'layer_calls.json').write_text(json.dumps(dict(
            forward=forward_calls, total=layer_calls), indent=2)+'\n')
        print('DEBUG_TRACE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
