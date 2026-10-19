"""Compare the three Ascend attention paths used by Transfusion.

This is a diagnostic only.  It measures the actual NPU kernels, including the
TND gather/scatter in the varlen path, and checks valid-token parity against a
dense native-GQA reference.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--batch', type=int, default=40)
    parser.add_argument('--query-length', type=int, default=1874)
    parser.add_argument('--key-length', type=int, default=2875)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--measurements', type=int, default=5)
    parser.add_argument('--min-query-ratio', type=float, default=0.69,
                        help='Shortest query row as a fraction of query-length')
    parser.add_argument('--min-prefix-ratio', type=float, default=0.75,
                        help='Shortest context prefix row as a fraction of its maximum')
    args = parser.parse_args()

    from enhance_transfusion.runtime import setup_runtime
    setup_runtime(4)
    import torch
    import torch_npu
    from torch.nn import functional as F
    from enhance_transfusion.layers import PackedAttentionPlan, packed_attention

    torch.npu.set_device(0)
    torch.manual_seed(906)
    args.output.mkdir(parents=True, exist_ok=False)
    b, sq, sk = args.batch, args.query_length, args.key_length
    q_heads, kv_heads, dim = 16, 8, 128

    # The acoustic branch has a context prefix followed by a valid acoustic
    # segment.  Keep both query and key lengths variable to match production.
    q_floor = max(1, int(sq * args.min_query_ratio))
    prefix_max = max(1, sk - sq)
    prefix_floor = max(1, int(prefix_max * args.min_prefix_ratio))
    q_lengths = torch.tensor(
        [q_floor + ((i * 37) % max(1, sq - q_floor + 1)) for i in range(b)],
        device='npu', dtype=torch.long)
    prefix_lengths = torch.tensor(
        [prefix_floor + ((i * 29) % max(1, prefix_max - prefix_floor + 1)) for i in range(b)],
        device='npu', dtype=torch.long)
    k_lengths = prefix_lengths + q_lengths
    q_valid = torch.arange(sq, device='npu')[None] < q_lengths[:, None]
    k_valid = torch.arange(sk, device='npu')[None] < k_lengths[:, None]
    # Keep a contiguous BSND copy as well as the BNSD view.  The production
    # projection path is BSND; comparing this explicitly catches a hidden
    # transpose/copy that a BNSD-only microbenchmark would miss.
    q_seq = torch.randn(b, sq, q_heads, dim, device='npu', dtype=torch.bfloat16)
    k_seq = torch.randn(b, sk, kv_heads, dim, device='npu', dtype=torch.bfloat16)
    v_seq = torch.randn(b, sk, kv_heads, dim, device='npu', dtype=torch.bfloat16)
    q = q_seq.transpose(1, 2)
    k = k_seq.transpose(1, 2)
    v = v_seq.transpose(1, 2)
    upstream = torch.randn_like(q)
    dense_mask = k_valid[:, None, None, :].expand(b, 1, sq, sk).contiguous()
    plan = PackedAttentionPlan.from_masks(q_valid, k_valid)

    def dense_native(a, b_, c):
        return torch_npu.npu_fusion_attention(
            a, b_, c, head_num=q_heads, input_layout='BNSD',
            atten_mask=~dense_mask, scale=dim ** -0.5, keep_prob=1.0)[0]

    def dense_expanded(a, b_, c):
        return torch_npu.npu_fusion_attention(
            a, b_.repeat_interleave(2, dim=1), c.repeat_interleave(2, dim=1),
            head_num=q_heads, input_layout='BNSD',
            atten_mask=~dense_mask, scale=dim ** -0.5, keep_prob=1.0)[0]

    def packed(a, b_, c):
        # The model calls this with contiguous BSND projections.
        return packed_attention(a, b_, c, plan=plan, sequence_first=True).transpose(1, 2)

    def measure(fn, sequence_first=False):
        values = []
        output = None
        for i in range(args.warmup + args.measurements):
            aa = (q_seq if sequence_first else q).detach().clone().requires_grad_()
            bb = (k_seq if sequence_first else k).detach().clone().requires_grad_()
            cc = (v_seq if sequence_first else v).detach().clone().requires_grad_()
            torch.npu.synchronize()
            start = time.perf_counter()
            output = fn(aa, bb, cc)
            output.backward(upstream)
            torch.npu.synchronize()
            elapsed = time.perf_counter() - start
            if i >= args.warmup:
                values.append(elapsed)
        return statistics.median(values), values, output, (aa, bb, cc)

    rows = []
    reference = None
    valid_q = q_valid[:, None, :, None].expand(b, q_heads, sq, dim)
    for name, fn, sequence_first in (('dense_expanded_gqa', dense_expanded, False),
                                     ('dense_native_gqa', dense_native, False),
                                     ('tnd_varlen_native_gqa', packed, True)):
        median, values, output, tensors = measure(fn, sequence_first)
        actual = output.detach().float()
        errors = None
        if reference is None:
            reference = actual
        else:
            errors = {
                'max_abs_valid_query': float((actual[valid_q] - reference[valid_q]).abs().max()),
                'relative_l2_valid_query': float(
                    (actual[valid_q] - reference[valid_q]).norm() / reference[valid_q].norm())}
        rows.append(dict(path=name, median_forward_backward_s=median,
                         samples_s=values, errors=errors,
                         peak_allocated_gib=float(torch.npu.max_memory_allocated() / 2**30)))
        del output, tensors
        torch.npu.empty_cache()
    result = dict(batch=b, query_length=sq, key_length=sk,
                  query_lengths=q_lengths.cpu().tolist(),
                  key_lengths=k_lengths.cpu().tolist(), rows=rows)
    (args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
