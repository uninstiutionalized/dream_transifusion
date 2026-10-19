"""Complete AR -> Mel flow -> BigVGAN inference, plus optimizer-free export."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .runtime import setup_runtime


def chunk_starts(length, chunk, overlap):
    if not 0 <= overlap < chunk:
        raise ValueError('Invalid chunk/overlap')
    starts = [0]
    while starts[-1] + chunk < length:
        starts.append(starts[-1] + chunk - overlap)
    return starts


def stitch(chunks, starts, length):
    output = torch.zeros(length)
    weight = torch.zeros(length)
    for i, (row, start) in enumerate(zip(chunks, starts)):
        row = row[:length-start].cpu().float()
        w = torch.ones_like(row)
        if i:
            overlap = max(0, starts[i-1] + chunks[i-1].numel() - start)
            overlap = min(overlap, row.numel())
            w[:overlap] *= torch.linspace(0, 1, overlap)
        if i + 1 < len(starts):
            overlap = max(0, start + row.numel() - starts[i+1])
            overlap = min(overlap, row.numel())
            w[-overlap:] *= torch.linspace(1, 0, overlap) if overlap else 1
        output[start:start+row.numel()] += row * w
        weight[start:start+row.numel()] += w
    return output / weight.clamp_min(1e-8)


@torch.no_grad()
def enhance(wav, model, frontend, vocoder, cfg, device, seed=0):
    from .runtime import sync
    opts = cfg['inference']
    chunk, overlap = int(opts['chunk_seconds'] * 24000), int(opts['overlap_seconds'] * 24000)
    starts = chunk_starts(wav.numel(), chunk, overlap)
    outputs, records = [], []
    for number, start in enumerate(starts):
        source = wav[start:start+chunk]
        prepared = frontend({'degraded': source[None], 'valid_lengths': torch.tensor([source.numel()])})
        sync(device)
        began = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=cfg['optim']['mixed_precision'] == 'bf16'):
            condition, condition_mask = model.encode_condition(prepared)
            if model.semantic_architecture == 'dream7b':
                codes, lengths, context, capped = model.generate_dlm(
                    condition, condition_mask, prepared['token_caps'],
                    steps=opts.get('semantic_steps', 2), temperature=opts['temperature'])
                semantic_label = 'dlm_s'
            else:
                codes, lengths, context, capped = model.generate(
                    condition, condition_mask, prepared['token_caps'], opts['temperature'])
                semantic_label = 'ar_s'
            sync(device)
            semantic_s = time.perf_counter() - began
            began = time.perf_counter()
            mel = model.sample_mel(prepared['noisy_mel'], prepared['mel_lengths'], context,
                                   steps=opts['steps'], cfg_strength=opts['cfg_strength'], seed=seed + number)
        sync(device)
        flow_s = time.perf_counter() - began
        if not bool(mel.isfinite().all()):
            raise FloatingPointError('Nonfinite generated Mel')
        began = time.perf_counter()
        wave = vocoder(mel.transpose(1, 2).float()).reshape(-1).float().cpu()
        if not bool(wave.isfinite().all()):
            raise FloatingPointError('Nonfinite generated waveform')
        wave = F.pad(wave, (0, max(0, source.numel() - wave.numel())))[:source.numel()]
        outputs.append(wave)
        records.append({'start': start, 'samples': source.numel(), 'semantic_tokens': int(lengths[0]),
                        'generation_capped': bool(capped[0]), semantic_label: semantic_s,
                        'semantic_fm_conditioning': getattr(model, 'semantic_fm_conditioning', 'gt_clean'),
                        'semantic_steps': opts.get('semantic_steps', 2) if model.semantic_architecture == 'dream7b' else None,
                        'flow_steps': opts['steps'], 'flow_s': flow_s,
                        'vocoder_s': time.perf_counter() - began})
    return stitch(outputs, starts, wav.numel()), records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--input')
    p.add_argument('--output-dir')
    p.add_argument('--device', default='auto')
    p.add_argument('--steps', type=int)
    p.add_argument('--semantic-steps', type=int,
                   help='Override Dream masked-DLM decoding steps; FM --steps is separate')
    p.add_argument('--cfg-strength', type=float)
    p.add_argument('--temperature', type=float)
    p.add_argument('--chunk-seconds', type=float, help='Override the saved maximum inference window')
    p.add_argument('--overlap-seconds', type=float, help='Override overlap between long-audio windows')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--export', help='Export inference-only checkpoint and exit')
    args = p.parse_args()
    from .runtime import resolve_checkpoint, export_checkpoint, load_checkpoint, device_audit
    if args.export:
        export_checkpoint(args.checkpoint, args.export)
        return
    if not args.input or not args.output_dir:
        p.error('--input and --output-dir are required for inference')
    saved = torch.load(resolve_checkpoint(args.checkpoint), map_location='cpu', weights_only=False)
    cfg = saved['config']
    del saved
    for key, value in (('steps', args.steps), ('semantic_steps', args.semantic_steps),
                       ('cfg_strength', args.cfg_strength),
                       ('temperature', args.temperature), ('chunk_seconds', args.chunk_seconds),
                       ('overlap_seconds', args.overlap_seconds)):
        if value is not None:
            cfg['inference'][key] = value
    from .config import validate
    validate(cfg)
    setup_runtime(cfg['runtime']['cpu_threads'])
    from enhance_dream.device import resolve_device, set_device
    from enhance_dream.sense_flow_decoder import load_bigvgan_vocoder
    from .data import Frontend
    from .model import build_model
    import soundfile as sf
    import torchaudio.functional as AF
    device = set_device(resolve_device(args.device))
    model = build_model(cfg, device)
    load_checkpoint(args.checkpoint, model)
    model.eval()
    frontend = Frontend(cfg, device, targets=False)
    vocoder = load_bigvgan_vocoder(local_path=cfg['vocoder_path'], device=device)
    audit = device_audit(model, frontend, device)
    from .runtime import canonical_device
    if any(p.device != canonical_device(device) for p in vocoder.parameters()):
        raise RuntimeError('Vocoder is not on the inference accelerator')
    actual_inputs = {}
    def audit_input(name):
        def hook(module, inputs):
            actual_inputs[name] = {'device': str(inputs[0].device), 'dtype': str(inputs[0].dtype),
                                   'shape': list(inputs[0].shape)}
            if inputs[0].device != canonical_device(device):
                raise RuntimeError(f'{name} received input on the wrong device')
        return hook
    hooks = [module.register_forward_pre_hook(audit_input(name)) for name, module in (
        ('whisper', model.condition_encoder.whisper.conv1),
        ('semantic', model.semantic.layers[0].input_layernorm),
        ('acoustic', model.acoustic.layers[0].input_layernorm), ('vocoder', vocoder))]
    source, out = Path(args.input), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = [source] if source.is_file() else sorted(x for x in source.rglob('*') if x.suffix.lower() in ('.wav', '.flac', '.ogg'))
    if not files:
        raise ValueError(f'No input audio: {source}')
    manifest = []
    for index, file in enumerate(files):
        audio, sr = sf.read(file, dtype='float32', always_2d=True)
        wav = torch.from_numpy(audio.T.copy()).mean(0)
        if wav.numel() == 0:
            raise ValueError(f'Empty audio: {file}')
        if sr != 24000:
            wav = AF.resample(wav, sr, 24000)
        restored, chunks = enhance(wav, model, frontend, vocoder, cfg, device, args.seed + index)
        relative = Path(file.name) if source.is_file() else file.relative_to(source)
        target = out / relative.with_suffix('.wav')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.resolve() == file.resolve() or target.exists():
            raise FileExistsError(f'Refusing to overwrite audio: {target}')
        sf.write(target, restored.numpy(), 24000, subtype='PCM_24')
        record = {'input': str(file), 'output': str(target), 'seed': args.seed + index,
                  'samples': restored.numel(), 'sample_rate': 24000, 'chunks': chunks}
        manifest.append(record)
        print('TF_INFER ' + json.dumps(record), flush=True)
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in manifest))
    (out / 'summary.json').write_text(json.dumps({'checkpoint': str(resolve_checkpoint(args.checkpoint)),
        'config': cfg, 'device': str(device), 'processed': len(manifest),
        'cfg_strength_cli_override': args.cfg_strength is not None,
        'device_audit': audit, 'actual_inputs': actual_inputs,
        'vocoder_device': str(next(vocoder.parameters()).device)}, indent=2) + '\n')
    for hook in hooks:
        hook.remove()


if __name__ == '__main__':
    main()
