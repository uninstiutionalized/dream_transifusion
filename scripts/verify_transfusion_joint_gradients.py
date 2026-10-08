"""Audit FM-only gradients with real Qwen/Whisper/S3 weights on one Ascend NPU."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/transfusion/smoke_prefix.yaml')
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    from enhance_transfusion.config import load_config
    from enhance_transfusion.runtime import setup_runtime, seed_all, device_audit
    cfg = load_config(args.config)
    if not cfg['model']['semantic_fm_grad'] or cfg['model']['noisy_mel_layout'] != 'prefix':
        parser.error('This audit requires joint gradients and the shared-projection prefix layout')
    setup_runtime(cfg['runtime']['cpu_threads'])
    import torch
    from accelerate import Accelerator
    from enhance_transfusion.model import build_model
    from enhance_transfusion.data import Frontend, fixture_batches
    acc = Accelerator(mixed_precision=cfg['optim']['mixed_precision'])
    if acc.device.type != 'npu' or acc.num_processes != 1:
        raise RuntimeError('Use one allocated Ascend NPU')
    seed_all(cfg['seed'])
    model = build_model(cfg, acc.device).train()
    frontend = Frontend(cfg, acc.device)
    raw = fixture_batches(cfg, durations=(2,), count=1)[0]
    batch = frontend(raw)
    audit = device_audit(model, frontend, acc.device)
    rows = []
    # Same 100-D projection in both variants: temporarily toggle only observed
    # Mel visibility for this diagnostic. No parameters/checkpoints are changed.
    for use_noisy in (True, False):
        model.use_noisy_mel = use_noisy
        for mode, name in enumerate(('gt', 'predicted', 'drop')):
            model.zero_grad(set_to_none=True)
            with acc.autocast():
                loss, metrics = model(batch, forced_modes=torch.full((1,), mode, device=acc.device),
                                      ntp_weight=0.0, fm_weight=1.0)
            acc.backward(loss)
            checks = {
                'semantic_k': model.semantic.layers[0].self_attn.k_proj,
                'semantic_v': model.semantic.layers[0].self_attn.v_proj,
                's3_embedding': model.s3_embedding,
                'whisper_layer_mix': model.condition_encoder.layer_mix,
                'whisper_projector': model.condition_encoder.projector,
                'acoustic_k': model.acoustic.layers[0].self_attn.k_proj,
                'mel_projection': model.mel_in,
            }
            norms = {}
            for key, module in checks.items():
                grads = [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
                if not grads or any(g.device.type != 'npu' or not bool(g.isfinite().all()) for g in grads):
                    raise AssertionError(f'{name}: invalid/missing NPU gradient for {key}')
                norms[key] = float(torch.stack([g.float().square().sum() for g in grads]).sum().sqrt())
                if norms[key] <= 0:
                    raise AssertionError(f'{name}: FM gradient did not reach {key}')
            assert bool(loss.isfinite())
            assert bool(model.s3_head.weight.grad.eq(0).all())
            assert all(p.grad is None for p in model.condition_encoder.whisper.parameters())
            assert all(p.grad is None for p in frontend.s3.parameters())
            if mode == 2:
                assert bool(model.s3_embedding.weight.grad[:model.codebook_size].eq(0).all())
            row = {'mode': name, 'use_noisy_mel': use_noisy, 'fm_loss': float(loss.detach()),
                   'generated_tokens': int(metrics['generated_lengths'].sum()), 'gradient_l2': norms}
            rows.append(row)
            print('TF_JOINT_GRAD ' + json.dumps(row), flush=True)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'joint_gradients.json').write_text(json.dumps({
        'config': cfg, 'ntp_weight_override': 0.0, 'optimizer_updates': 0,
        'sources': raw['sources'], 'device_audit': audit, 'results': rows}, indent=2) + '\n')
    print('TF_JOINT_GRAD_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
