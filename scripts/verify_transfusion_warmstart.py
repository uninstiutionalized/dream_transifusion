#!/usr/bin/env python3
"""Audit real Dream warmstart with isolated FM and masked-S3 gradients on NPU."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--init-checkpoint', required=True)
    p.add_argument('--output-dir', required=True, type=Path)
    args = p.parse_args()
    from enhance_joint_cfm.config import load_config
    from enhance_joint_cfm.runtime import setup_runtime, build_joint_warmstart, device_audit
    cfg = load_config(args.config)
    setup_runtime(cfg['runtime']['cpu_threads'])
    import torch
    from enhance_joint_cfm.data import Frontend, fixture_batches
    device = torch.device('npu:0')
    torch.npu.set_device(device)
    model = build_joint_warmstart(os.environ.get('TRANSFUSION_INIT_CHECKPOINT', args.init_checkpoint),
                                 cfg, device, source_path=args.init_checkpoint).train()
    frontend = Frontend(cfg, device)
    raw = fixture_batches(cfg, durations=(2,), count=2)[0]
    with torch.autocast('npu', dtype=torch.bfloat16):
        batch = frontend(raw)

    def norm(module):
        grads = [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
        if not grads or any(g.device.type != 'npu' or not bool(g.isfinite().all()) for g in grads):
            raise AssertionError('Missing, misplaced or nonfinite gradient')
        value = float(torch.stack([g.float().square().sum() for g in grads]).sum().sqrt())
        if value <= 0:
            raise AssertionError('Gradient is zero')
        return value

    rows = []
    for name, s3_weight, fm_weight in [('flow_only', 0., 1.), ('s3_only', 1., 0.)]:
        model.zero_grad(set_to_none=True)
        with torch.autocast('npu', dtype=torch.bfloat16):
            loss, metrics = model(batch, forced_modes=torch.zeros(2, dtype=torch.long, device=device),
                                  ntp_weight=s3_weight, fm_weight=fm_weight)
        loss.backward()
        layer_norms = [{key: norm(getattr(layer.self_attn, key)) for key in ('k_proj', 'v_proj')}
                       for layer in model.semantic.layers]
        checks = dict(whisper_projector=norm(model.condition_encoder.projector),
                      whisper_layer_mix=norm(model.condition_encoder.layer_mix))
        if name == 'flow_only':
            checks['acoustic'] = norm(model.acoustic.layers[0].self_attn.q_proj)
            assert model.s3_head.weight.grad is None or not bool(model.s3_head.weight.grad.any())
        else:
            checks['s3_head'] = norm(model.s3_head)
        assert all(p.grad is None for p in model.condition_encoder.whisper.parameters())
        assert all(p.grad is None for p in frontend.s3.parameters())
        row = dict(loss=name, loss_value=float(loss.detach()), layer_kv_lora_l2=layer_norms,
                   gradient_l2=checks, optimizer_updates=0)
        rows.append(row)
        print('TF_WARMSTART_GRAD ' + json.dumps(row), flush=True)
        del loss, metrics
    audit = device_audit(model, frontend, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'joint_gradients.json').write_text(json.dumps(dict(
        config=cfg, initialization=model.initialization, fixtures=raw['sources'],
        device_audit=audit, results=rows), indent=2) + '\n')
    print('TF_WARMSTART_GRAD_COMPLETE layers=' + str(len(model.semantic.layers)), flush=True)


if __name__ == '__main__':
    main()
