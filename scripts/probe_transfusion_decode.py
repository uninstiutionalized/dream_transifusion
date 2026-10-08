"""Compare generic SDPA and CANN incremental attention for real decode shapes."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', required=True)
    args = p.parse_args()
    import torch
    import torch_npu
    from torch.nn import functional as F
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(torch.ops.npu.npu_fused_infer_attention_score.default._schema, flush=True)
    records = []
    with torch.no_grad():
        for batch in (1, 2):
            for length in (512, 1024, 1109):
                q = torch.randn(batch, 16, 1, 128, device='npu', dtype=torch.bfloat16)
                k = torch.randn(batch, 8, 1152, 128, device='npu', dtype=torch.bfloat16)[:, :, :length]
                v = torch.randn(batch, 8, 1152, 128, device='npu', dtype=torch.bfloat16)[:, :, :length]
                mask = torch.ones(batch, 1, 1, length, dtype=torch.bool, device='npu')
                mask[0, :, :, 32:36] = False
                blocked = ~mask
                def sdpa():
                    return F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1),
                                                         v.repeat_interleave(2, 1), attn_mask=mask)
                def incremental():
                    return torch_npu.npu_fused_infer_attention_score(q, k, v,
                        num_heads=16, num_key_value_heads=8, input_layout='BNSD',
                        scale=128**-.5, atten_mask=blocked)[0]
                expected, actual = sdpa(), incremental()
                torch.testing.assert_close(actual.float(), expected.float(), atol=.004, rtol=.02)
                record = {'batch': batch, 'kv_length': length,
                          'max_error': float((actual.float()-expected.float()).abs().max())}
                for name, fn in (('sdpa', sdpa), ('incremental', incremental)):
                    for _ in range(5):
                        fn()
                    torch.npu.synchronize()
                    start = time.perf_counter()
                    for _ in range(50):
                        fn()
                    torch.npu.synchronize()
                    record[name + '_ms'] = (time.perf_counter()-start)*1000/50
                records.append(record)
                print('TF_DECODE_PROBE ' + json.dumps(record), flush=True)
    (out / 'results.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
