"""Localize RT-SEMamba CPU/NPU disagreement on the same first spectral frame.

Hooks synchronize each module and are for correctness only, never timing.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from .adapters import load_adapter
from .dsp import AudioStream
from .validate import error


def tensors(value):
    if isinstance(value, torch.Tensor):
        return [value.detach().cpu().clone()]
    if isinstance(value, (tuple, list)):
        return [t for v in value for t in tensors(v)]
    return []


def capture(model):
    records = {}
    handles = []
    for name, module in model.named_modules():
        def hook(mod, inputs, outputs, key=name):
            records.setdefault(key, []).append((tensors(inputs), tensors(outputs)))
        handles.append(module.register_forward_hook(hook))
    return records, handles


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='rt_semamba_kd1')
    p.add_argument('--device', default='npu:2')
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--keep-origin-dtype', action='store_true')
    a = p.parse_args()
    import torch_npu
    torch.set_num_threads(4)
    torch.npu.set_device(a.device)
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False
    if a.keep_origin_dtype:
        torch.npu.set_option({'ACL_PRECISION_MODE': 'must_keep_origin_dtype'})
    cpu = load_adapter(a.model, 'cpu')
    npu = load_adapter(a.model, a.device)
    audio, sr = sf.read(a.input, dtype='float32', always_2d=True)
    stream = AudioStream(cpu, sr)
    frames = []
    stream.dsp.frame_fn = lambda z: (frames.append(z.clone()) or z)
    stream.process(audio[:round(sr*.1)])
    if not frames:
        raise RuntimeError('No full first frame in the first 100 ms packet')
    spec = frames[0]
    mag = spec.abs().clamp_min(1e-10).pow(cpu.compression)[None, :, None]
    phase = spec.angle()[None, :, None]
    cpu.reset(); npu.reset()
    left, hooks = capture(cpu.model)
    c = cpu.model(mag, phase)
    for h in hooks: h.remove()
    right, hooks = capture(npu.model)
    n = npu.model(mag.to(a.device), phase.to(a.device))
    for h in hooks: h.remove()
    modules = dict(cpu.model.named_modules())
    rows = []
    stateless = (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Linear,
                 torch.nn.LayerNorm, torch.nn.PReLU, torch.nn.SiLU, torch.nn.GELU)
    for name, values in left.items():
        for index, (ci, co) in enumerate(values):
            ni, no = right[name][index]
            row = dict(name=name, call=index, type=type(modules[name]).__name__,
                       input=[error(x.numpy(), y.numpy()) for x, y in zip(ci, ni)],
                       output=[error(x.numpy(), y.numpy()) for x, y in zip(co, no)])
            if isinstance(modules[name], stateless):
                reference = tensors(modules[name](*ni))
                row['same_input_cpu_npu'] = [error(x.numpy(), y.numpy()) for x, y in zip(reference, no)]
            rows.append(row)
    circular = np.angle(np.exp(1j*(c[1].numpy().astype(float)-n[1].cpu().numpy())))
    result = dict(model=a.model, input=str(a.input), device=a.device,
                  metadata=npu.metadata,
                  precision_mode='must_keep_origin_dtype' if a.keep_origin_dtype else 'default',
                  magnitude=error(c[0].numpy(), n[0].cpu().numpy()),
                  phase_max_radians=float(abs(circular).max()), modules=rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='modules'}), flush=True)


if __name__ == '__main__':
    main()
