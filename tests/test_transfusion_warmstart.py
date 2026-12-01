import copy

import pytest
import torch

from enhance_joint_cfm.config import DEFAULTS
from enhance_joint_cfm.layers import LoRALinear, merge_frozen_lora_weights
from enhance_joint_cfm.runtime import (build_joint_warmstart, training_state, seed_all,
                                         make_optimizer, load_checkpoint)
from test_transfusion_dream_native_kv import _tiny_dream_transfusion


def builder(cfg, device, *, merge_frozen_lora=False):
    model = _tiny_dream_transfusion('dlm_latent')
    model.configure_training(dict(semantic_mode='frozen', acoustic_mode='full',
                                  lora_rank=2, lora_alpha=4, lora_dropout=0.))
    model.semantic_fm_grad = False
    for parameter in model.semantic.parameters():
        parameter.data = parameter.data.bfloat16()
    return model.to(device)


def fixture(tmp_path):
    # Exercise the retained checkpoint loader independently of retired run YAMLs.
    target = copy.deepcopy(DEFAULTS)
    target['model'].update(semantic_architecture='dream7b', semantic_mode='lora',
                           semantic_fm_grad=True, semantic_fm_conditioning='dlm_latent',
                           noisy_mel_layout='prefix')
    source = copy.deepcopy(target)
    source['model'].update(semantic_mode='frozen', semantic_fm_grad=False)
    seed_all(source['seed'])
    model = builder(source, 'cpu')
    with torch.no_grad():
        model.mel_out.weight.fill_(0.125)
    path = tmp_path / 'source.pt'
    torch.save(dict(format='qwen3_transfusion_v1', config=source, update=90000,
                    model=training_state(model), optimizer={'must_not_restore': True}), path)
    return model, source, target, path


def test_warmstart_preserves_source_heads_adapters_and_acoustic_resets_adam(tmp_path):
    source_model, source, target, path = fixture(tmp_path)
    joint = build_joint_warmstart(path, target, 'cpu', builder=builder)
    for key, expected in source_model.state_dict().items():
        assert torch.equal(joint.state_dict()[key].float(), expected.float()), key
    assert joint.semantic_fm_grad and joint.semantic_mode == 'lora'
    assert joint.s3_head.weight.requires_grad
    for module in joint.semantic.modules():
        if isinstance(module, LoRALinear):
            assert module.lora_a.requires_grad and module.lora_a.dtype == torch.float32
            assert not module.base.weight.requires_grad
            assert module.merged_weight is None
    assert not make_optimizer(joint, target['optim']).state
    assert joint.initialization['joint_warmstart']['start_update'] == 0
    assert joint.initialization['joint_warmstart']['source_update'] == 90000
    # Exact resume still rejects changing the gradient semantics.
    with pytest.raises(ValueError, match='semantic_fm_grad mismatch'):
        load_checkpoint(path, joint)


def test_warmstart_rejects_incomplete_acoustic_state_or_changed_base(tmp_path):
    _, _, target, path = fixture(tmp_path)
    changed = copy.deepcopy(target)
    changed['seed'] += 1
    with pytest.raises(ValueError, match='initialization: seed'):
        build_joint_warmstart(path, changed, 'cpu', builder=builder)
    payload = torch.load(path, weights_only=False)
    payload['model'].pop(next(iter(payload['model'])))
    torch.save(payload, path)
    with pytest.raises(ValueError, match='parameter mismatch'):
        build_joint_warmstart(path, target, 'cpu', builder=builder)


def test_flow_alone_reaches_each_layer_lora_and_s3_loss_reaches_head(tmp_path):
    _, _, target, path = fixture(tmp_path)
    model = build_joint_warmstart(path, target, 'cpu', builder=builder)
    # CPU fake branch uses fp32 activations; preserve the tested weight values.
    model.float()
    model.semantic_mask_ratio_min = model.semantic_mask_ratio_max = 0.5
    data = dict(condition=torch.randn(2, 3, 16), condition_mask=torch.ones(2, 3, dtype=torch.bool),
                codes=torch.tensor([[1, 2, 3, 4], [2, 1, 0, 3]]), code_lengths=torch.tensor([4, 4]),
                clean_mel=torch.randn(2, 5, 4), noisy_mel=torch.randn(2, 5, 4),
                mel_lengths=torch.tensor([5, 5]), token_caps=torch.tensor([5, 5]))
    for s3, fm in [(0., 1.), (1., 0.)]:
        model.zero_grad(set_to_none=True)
        loss, _ = model(data, forced_modes=torch.zeros(2, dtype=torch.long), ntp_weight=s3, fm_weight=fm)
        loss.backward()
        for layer in model.semantic.layers:
            for name in ('k_proj', 'v_proj'):
                grad = getattr(layer.self_attn, name).lora_b.grad
                assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
        assert bool(model.s3_head.weight.grad.abs().sum() > 0) == bool(s3)


def test_enabling_joint_clears_inference_merge_cache(tmp_path):
    model, _, _, _ = fixture(tmp_path)
    merge_frozen_lora_weights(model.semantic)
    weights = {name: value.clone() for name, value in model.state_dict().items()}
    model.enable_joint_from_frozen()
    assert all(m.merged_weight is None for m in model.semantic.modules() if isinstance(m, LoRALinear))
    assert all(torch.equal(value.float(), model.state_dict()[name].float()) for name, value in weights.items())
