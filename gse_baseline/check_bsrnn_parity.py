"""Compare the same official BSRNN flow trajectory on CPU and Ascend."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'sources/urgent2026_challenge_track1'))
    from baseline_code.flow_model import FlowSEModel
    os.environ.update(GSE_DETERMINISTIC_NOISE='1', GSE_NOISE_SEED='0')
    wav, sr = sf.read(args.input, dtype='float32')
    wav = torch.from_numpy(wav[:int(sr * args.seconds)]).reshape(1, -1)
    model = FlowSEModel.load_from_checkpoint(str(args.checkpoint), map_location='cpu')
    model.eval()
    results = {}
    timings = {}
    with torch.inference_mode():
        for dev in ['cpu', 'npu:0']:
            model.to(dev)
            y = wav.to(dev)
            lens = torch.tensor([y.shape[-1]], device=dev)
            if dev.startswith('npu'):
                torch.npu.synchronize()
            start = time.perf_counter()
            enhanced = model.enhance(y, sr, lens, N=15)
            enhanced = enhanced / enhanced.abs().max() * .9
            result = enhanced.cpu().numpy().ravel()
            timings[dev] = time.perf_counter() - start
            results[dev] = result
            sf.write(args.output / (dev.replace(':', '_') + '.wav'), result, sr, subtype='FLOAT')
            print(dev, timings[dev], flush=True)
    a, b = results['cpu'], results['npu:0']
    metrics = dict(input=str(args.input.resolve()), samples=len(a), sample_rate=sr,
                   steps=15, seed=0, timings=timings, finite=bool(np.isfinite(b).all()),
                   correlation=float(np.corrcoef(a, b)[0, 1]),
                   rmse=float(np.sqrt(np.mean((a-b)**2))),
                   relative_rmse=float(np.linalg.norm(a-b)/np.linalg.norm(a)),
                   max_abs_error=float(np.abs(a-b).max()))
    os.environ.pop('GSE_DETERMINISTIC_NOISE')
    from baseline_code.models.odes import FLOWMATCHING
    prior = FLOWMATCHING()
    noise_stats = {}
    for dev in ['cpu', 'npu:0']:
        y = torch.zeros((1, 1, 1024, 1024), dtype=torch.complex64, device=dev)
        _, noise = prior.prior_sampling(y.shape, y)
        z = noise.cpu()
        noise_stats[dev] = dict(real_var=z.real.var().item(), imag_var=z.imag.var().item())
    metrics['prior_component_variance'] = noise_stats
    (args.output/'parity.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print(json.dumps(metrics), flush=True)
    if not metrics['finite'] or metrics['correlation'] < .999 or metrics['relative_rmse'] > .01:
        raise RuntimeError('CPU/NPU parity tolerance failed')
    if any(abs(v-.5) > .01 for stats in noise_stats.values() for v in stats.values()):
        raise RuntimeError('Complex prior differs from official unit power normal')


if __name__ == '__main__':
    main()
