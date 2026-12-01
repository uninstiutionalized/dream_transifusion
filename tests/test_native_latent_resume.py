"""Legacy Native-latent checkpoints must resume without changing the model."""
import copy
import random

import pytest
import torch

from enhance_joint_cfm.config import ROOT, load_config
from enhance_joint_cfm.runtime import load_checkpoint, set_learning_rates


class TinyNative(torch.nn.Linear):
    semantic_architecture = 'native_latent_cfm'
    semantic_fm_conditioning = 'continuous_latent'
    semantic_fm_grad = True
    noisy_mel_layout = 'concat'
    use_noisy_mel = True


def fixture_payload():
    model = TinyNative(2, 2)
    optimizer = torch.optim.AdamW([
        {'params': [model.weight], 'name': 'semantic'},
        {'params': [model.bias], 'name': 'acoustic'},
    ], lr=1e-4)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    cfg = load_config(ROOT / 'configs/transfusion/native_latent_cfm_joint_20k40k_stage1.yaml')
    cfg['step_plan'] = '20k_40k'
    payload = dict(format='qwen3_transfusion_v1', config=cfg, update=20000,
                   model=model.state_dict(), optimizer=optimizer.state_dict(),
                   rng=[dict(python=random.getstate(), torch=torch.get_rng_state())],
                   data_state=dict(cursor=[121, 55], audio_seconds=63669625.0))
    return model, optimizer, payload


def test_native_stage2_restores_weights_adam_and_cursor(tmp_path):
    source, optimizer, payload = fixture_payload()
    path = tmp_path / 'model_20000.pt'
    torch.save(payload, path)
    target, target_optimizer, _ = fixture_payload()
    stage2 = load_config(ROOT / 'configs/transfusion/native_latent_cfm_joint_20k40k_stage2.yaml')
    stage2['step_plan'] = '20k_40k'
    saved = load_checkpoint(path, target, target_optimizer, expected_config=stage2, world_size=1)
    assert saved['update'] == 20000 and saved['data_state'] == payload['data_state']
    for a, b in zip(source.parameters(), target.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    for a, b in zip(optimizer.state.values(), target_optimizer.state.values()):
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    set_learning_rates(target_optimizer, stage2['optim'], 20000)
    assert [g['lr'] for g in target_optimizer.param_groups] == [1.5e-5, 1.5e-5]
    changed = copy.deepcopy(stage2)
    changed['model']['cfm_depth'] = 28
    with pytest.raises(ValueError, match='configuration mismatch: model'):
        load_checkpoint(path, target, target_optimizer, expected_config=changed, world_size=1)


@pytest.mark.parametrize('architecture,condition,layout', [
    ('native_latent_cfm', 'predicted_tokens', 'prefix'),
    ('native_latent_cfm', 'gt_clean', 'concat'),
    ('qwen', 'gt_clean', 'prefix'),
])
def test_native_alias_does_not_accept_other_condition_paths(tmp_path, architecture, condition, layout):
    target, _, payload = fixture_payload()
    payload['config']['model'].update(semantic_architecture=architecture,
        semantic_fm_conditioning=condition, noisy_mel_layout=layout)
    target.semantic_architecture = architecture
    path = tmp_path / 'wrong_condition.pt'
    torch.save(payload, path)
    with pytest.raises(ValueError, match='semantic_fm_conditioning mismatch'):
        load_checkpoint(path, target)
