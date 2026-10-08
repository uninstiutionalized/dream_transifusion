#!/usr/bin/env python3
"""Short real-weight/audio CUDA verification; writes metrics, never a full checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/transfusion/qwen3_06b_prefix.yaml')
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    import torch
    from enhance_transfusion.config import load_config
    from enhance_transfusion.runtime import (setup_runtime, seed_all, set_device, make_optimizer,
        set_learning_rates, sync, device_audit, metric_record)
    from enhance_transfusion.data import Frontend, create_loader
    from enhance_transfusion.model import build_model
    from enhance_dream.sense_flow_decoder import load_bigvgan_vocoder

    cfg = load_config(args.config)
    setup_runtime(cfg['runtime']['cpu_threads'])
    device = set_device('cuda:0')
    seed_all(cfg['seed'])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'verification.json').exists():
        raise FileExistsError('Use a new verification output directory')
    cfg['batch'].update(frames_per_rank=192, max_samples=2, max_seconds=1., reference_world_size=1, window_samples=64)
    cfg['data'].update(seconds=1., num_workers=1)
    print('TF_VERIFY_CONFIG ' + json.dumps(dict(optim=cfg['optim'], conditioning=cfg['conditioning'],
        batch=cfg['batch'], initialization=cfg['qwen_path'], cfg_strength=.5, steps=2)), flush=True)
    # Verify a consumed cursor is independent of prefetched worker tickets.
    loader = create_loader(cfg)
    iterator = iter(loader)
    raw = next(iterator)
    loader.batch_sampler.close()
    for _ in iterator:
        pass
    if hasattr(iterator, '_shutdown_workers'):
        iterator._shutdown_workers()
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, config=cfg,
        paths=[r['metadata']['path'] for r in raw], clean_shapes=[list(r['clean'].shape) for r in raw])
    model = build_model(cfg, device)
    optimizer = make_optimizer(model, cfg['optim'])
    frontend = Frontend(cfg, device)
    prepared = frontend(raw)
    # CPU and CUDA use exactly the same SenSE/Whisper spectral definitions.
    cpu_frontend = Frontend(cfg, 'cpu', targets=False)
    from torch.nn.utils.rnn import pad_sequence
    cpu = cpu_frontend(dict(degraded=pad_sequence([r['degraded'] for r in raw], batch_first=True),
        valid_lengths=torch.tensor([r['clean'].numel() for r in raw])))
    for key in ('noisy_mel', 'whisper_mel'):
        torch.testing.assert_close(prepared[key].cpu(), cpu[key], rtol=1e-3, atol=2e-3)
    report['spectral_max_error'] = {key: float((prepared[key].cpu() - cpu[key]).abs().max())
                                  for key in ('noisy_mel', 'whisper_mel')}
    report['training'] = []
    model.train()
    for update in range(2):
        seed_all(cfg['seed'] + update)
        set_learning_rates(optimizer, cfg['optim'], update)
        sync(device)
        began = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            modes = (torch.arange(len(raw), device=device) + update) % 2 * 2
            loss, metrics = model(prepared, forced_modes=modes, p_pred=0., p_drop=.2)
        loss.backward()
        if update == 0:
            report['devices'] = device_audit(model, frontend, device, require_grad=True)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['optim']['max_grad_norm'])
        if not bool(loss.isfinite() & norm.isfinite()):
            raise FloatingPointError('Nonfinite full-model training loss/gradient')
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        sync(device)
        record = dict(update=update + 1, seconds=time.perf_counter()-began, grad_norm=float(norm),
            learning_rates=[g['lr'] for g in optimizer.param_groups], **metric_record(metrics))
        report['training'].append(record)
        print('TF_VERIFY_STEP ' + json.dumps(record), flush=True)
    # Inference must have no clean waveforms or teacher-forced S3 input.
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        observed = {key: prepared[key] for key in ('whisper_mel', 'whisper_lengths')}
        condition, mask = model.encode_condition(observed)
        codes, lengths, context, capped = model.generate(condition, mask, prepared['token_caps'])
        mel = model.sample_mel(prepared['noisy_mel'], prepared['mel_lengths'], context,
                               steps=2, cfg_strength=.5)
    vocoder = load_bigvgan_vocoder(local_path=cfg['vocoder_path'], device=device)
    with torch.no_grad():
        waveform = vocoder(mel.transpose(1, 2).float())
    if not bool(mel.isfinite().all() & waveform.isfinite().all()):
        raise FloatingPointError('Nonfinite AR/flow/vocoder output')
    report.update(generated_lengths=lengths.tolist(), token_caps=prepared['token_caps'].tolist(),
        generation_capped=capped.tolist(), mel_shape=list(mel.shape), waveform_shape=list(waveform.shape),
        peak_memory_gib=torch.cuda.max_memory_allocated()/2**30)
    (out / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print('TF_VERIFY_COMPLETE ' + str(out / 'verification.json'), flush=True)


if __name__ == '__main__':
    main()
