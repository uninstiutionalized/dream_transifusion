"""Isolated current-vs-native GQA cost probe; never changes production models."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    from enhance_transfusion.runtime import setup_runtime
    setup_runtime(4)
    import torch
    import torch_npu
    from enhance_transfusion.layers import attention
    torch.npu.set_device(0)
    torch.manual_seed(666)
    args.output.mkdir(parents=True, exist_ok=False)

    def native(q, k, v, mask):
        return torch_npu.npu_fusion_attention(q, k, v, head_num=q.shape[1],
            input_layout='BNSD', atten_mask=~mask, scale=q.shape[-1]**-.5,
            keep_prob=1., sparse_mode=0)[0]

    rows = []
    for name, batch, qlen, klen in [('parity', 2, 17, 29),
                                  ('semantic', 40, 1001, 1001),
                                  ('acoustic', 40, 1874, 2875)]:
        tensors = [torch.randn(batch, heads, length, 128, device='npu',
            dtype=torch.bfloat16).requires_grad_() for heads, length in
            [(16, qlen), (8, klen), (8, klen)]]
        mask = torch.ones(batch, 1, qlen, klen, device='npu', dtype=torch.bool)
        if name == 'semantic':
            mask &= torch.ones(qlen, klen, device='npu', dtype=torch.bool).tril()
        else:
            mask[0, :, :, -7:] = False
        upstream = torch.randn(batch, 16, qlen, 128, device='npu', dtype=torch.bfloat16)
        reference = None
        for label, fn in [('current_expanded_gqa', attention), ('native_gqa', native)]:
            times = []
            for iteration in range(5):
                for tensor in tensors:
                    tensor.grad = None
                torch.npu.synchronize()
                begin = time.perf_counter()
                output = fn(*tensors, mask)
                output.backward(upstream)
                torch.npu.synchronize()
                if iteration >= 2:
                    times.append(time.perf_counter()-begin)
                del output
            row = dict(shape=name, implementation=label, batch=batch, qlen=qlen,
                klen=klen, forward_backward_median_s=statistics.median(times), samples_s=times)
            if name == 'parity':
                output = fn(*tensors, mask)
                actual = [output.detach().cpu().float()] + [x.grad.cpu().float() for x in tensors]
                del output
                if reference is None:
                    reference = actual
                else:
                    row['errors'] = [dict(max_abs=float((a-b).abs().max()),
                        relative_l2=float((a-b).norm()/b.norm())) for a,b in zip(actual, reference)]
            rows.append(row)
            print(json.dumps(row), flush=True)
        del tensors, mask, upstream
    (args.output/'results.json').write_text(json.dumps(rows, indent=2)+'\n')


if __name__ == '__main__':
    main()
