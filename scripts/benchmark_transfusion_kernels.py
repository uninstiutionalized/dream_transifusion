#!/usr/bin/env python3
"""Bounded CUDA forward/backward microbenchmarks at real training dimensions."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--batch', type=int, default=40)
    parser.add_argument('--iterations', type=int, default=5)
    args = parser.parse_args()
    import torch
    from enhance_transfusion.fast_ops import (PackedAttention, eager_rms_norm, fused_rms_norm,
                                              eager_rotary, fused_rotary)
    from enhance_transfusion.layers import attention, rotary_factors
    torch.set_num_threads(4)
    torch.manual_seed(7)
    results = []

    def measure(name, function, leaves):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        values = []
        for i in range(args.iterations + 2):
            for x in leaves:
                x.grad = None
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = function()
            output.backward(torch.ones_like(output))
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if i >= 2:
                values.append(elapsed)
            del output
        row = dict(name=name, seconds=values, mean_s=statistics.mean(values),
                   median_s=statistics.median(values), peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        results.append(row)
        print(json.dumps(row), flush=True)
        Path(args.output).write_text(json.dumps(dict(batch=args.batch, results=results), indent=2)+'\n')
        for x in leaves:
            x.grad = None

    for branch, tq, tk in [('semantic', 1001, 1001), ('acoustic', 1874, 2875)]:
        q = torch.randn(args.batch, 16, tq, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(args.batch, 8, tk, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        qm = torch.ones(args.batch, tq, device='cuda', dtype=torch.bool)
        km = qm if branch == 'semantic' else torch.ones(args.batch, tk, device='cuda', dtype=torch.bool)
        if branch == 'acoustic':
            km[:max(1, args.batch//5), 501:1001] = False
        plan = PackedAttention.from_masks(qm, km, causal=branch == 'semantic')
        mask = km[:, None, None]
        if branch == 'semantic':
            mask = mask & (torch.arange(tq, device='cuda')[:, None] >= torch.arange(tk, device='cuda')[None])[None, None]
        for name, m in [('sdpa', mask), ('flash', plan), ('sdpa_repeat', mask)]:
            measure(branch+'_'+name, lambda: attention(q, k, v, m), [q, k, v])
        del q, k, v, qm, km, plan, mask, m
        gc.collect()
        torch.cuda.empty_cache()

    for width in (128, 1024):
        heads = 16 if width == 128 else 1
        x = torch.randn(args.batch, 1874, heads, width, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(width, device='cuda', requires_grad=True)
        for name, op in [('eager', eager_rms_norm), ('fused', fused_rms_norm), ('eager_repeat', eager_rms_norm)]:
            measure(f'norm{width}_{name}', lambda: op(x, w, 1e-6), [x, w])
        del x, w
        gc.collect()
        torch.cuda.empty_cache()
    x = torch.randn(args.batch, 1874, 16, 128, device='cuda', dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    pos = torch.arange(1874, device='cuda')[None].expand(args.batch, -1)
    c, s = rotary_factors(pos, 128, 1e6, x.dtype)
    for name, op in [('eager', eager_rotary), ('fused', fused_rotary), ('eager_repeat', eager_rotary)]:
        measure('rope_'+name, lambda: op(x, c, s), [x])


if __name__ == '__main__':
    main()
