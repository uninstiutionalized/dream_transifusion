"""Separate DSP rounding from repeatability and BF16 S3 quantizer sensitivity."""
import copy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from enhance_transfusion.config import load_config
    from enhance_transfusion.runtime import setup_runtime, seed_all
    from enhance_transfusion.data import Frontend, create_loader
    setup_runtime(4)
    cfg = load_config(ROOT / 'configs/transfusion/qwen3_06b_prefix_10s_stage1.yaml')
    cfg['data']['num_workers'] = 0
    seed_all(cfg['seed'])
    loader = create_loader(cfg, num_processes=cfg['batch']['reference_world_size'], rank=0)
    raw = next(iter(loader))
    loader.batch_sampler.close()
    cpu = Frontend(cfg, 'npu')
    fast = copy.deepcopy(cfg)
    fast['data']['spectral_device'] = 'npu'
    npu = Frontend(fast, 'npu', targets=False)
    npu.s3 = cpu.s3
    quantize = cpu.s3.quantize
    inputs = []
    def capture(mel, lengths):
        inputs.append((mel.clone(), lengths.clone()))
        return quantize(mel, lengths)
    cpu.s3.quantize = capture
    rows = []
    with torch.no_grad(), torch.autocast('npu', dtype=torch.bfloat16):
        for name, frontend in [('cpu', cpu), ('npu', npu), ('cpu_repeat', cpu), ('npu_repeat', npu)]:
            torch.npu.synchronize()
            begin = time.perf_counter()
            batch = frontend(raw)
            torch.npu.synchronize()
            rows.append((name, batch['codes'], time.perf_counter()-begin))
    mel_cpu, mel_npu = inputs[0][0], inputs[1][0]
    result = dict(total_codes=rows[0][1].numel(), comparisons={
        f'{rows[a][0]}_vs_{rows[b][0]}': int((rows[a][1] != rows[b][1]).sum())
        for a, b in [(0, 1), (0, 2), (1, 3)]}, frontend_seconds={n:t for n, _, t in rows},
        s3_features=dict(max_abs=float((mel_cpu-mel_npu).abs().max()),
                         mean_abs=float((mel_cpu-mel_npu).abs().mean()),
                         bf16_input_difference_fraction=float((mel_cpu.bfloat16()!=mel_npu.bfloat16()).float().mean()),
                         cpu_stride=list(mel_cpu.stride()), npu_stride=list(mel_npu.stride())))
    # This is a diagnostic only: production S3 precision remains unchanged.
    with torch.no_grad(), torch.autocast('npu', enabled=False):
        ca, _ = quantize(*inputs[0])
        cb, _ = quantize(*inputs[1])
    result['fp32_encoder_cross_frontend_code_differences'] = int((ca != cb).sum())
    print('FRONTEND_REPEATABILITY '+json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
