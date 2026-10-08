"""Curriculum transition, independent schedules, and restart behavior."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from enhance_transfusion.config import ROOT, load_config, validate_training_resume
from enhance_transfusion.runtime import make_optimizer, set_learning_rates, save_checkpoint, load_checkpoint
from scripts.train_transfusion_two_stage import plan_stages
from test_transfusion import tiny, batch


def stages():
    return [load_config(ROOT / f'configs/transfusion/qwen3_06b_prefix_10s_stage{i}.yaml') for i in (1, 2)]


def test_entries_and_ablation_share_curriculum_and_inventory():
    first, second = stages()
    assert load_config(ROOT / 'configs/transfusion/qwen3_06b_prefix.yaml') == load_config(
        ROOT / 'configs/transfusion/qwen3_06b_prefix_10s_stage1.yaml')
    assert first['optim']['max_updates'] == second['optim']['schedule_start_update'] == 100000
    assert second['optim']['max_updates'] == 300000
    assert first['data']['config'] == second['data']['config']
    assert first['data']['degradation'].endswith('v2_stage1_balanced.yaml')
    assert second['data']['degradation'].endswith('v2_stage2_hard.yaml')
    for stage, cfg in enumerate((first, second), 1):
        ablation = load_config(ROOT / f'configs/transfusion/qwen3_06b_prefix_10s_no_noisy_stage{stage}.yaml')
        ablation['output_dir'] = cfg['output_dir']
        assert ablation['model']['use_noisy_mel'] is False
        ablation['model']['use_noisy_mel'] = True
        assert ablation == cfg


def test_config_inheritance_rejects_cycles_and_unknown_fields(tmp_path):
    a, b = tmp_path / 'a.yaml', tmp_path / 'b.yaml'
    a.write_text('extends: b.yaml\n')
    b.write_text('extends: a.yaml\n')
    with pytest.raises(ValueError, match='cycle'):
        load_config(a)
    b.write_text('optim:\n  unknown: 1\n')
    with pytest.raises(ValueError, match='Unknown configuration'):
        load_config(a)


def test_stage_two_requires_completed_boundary_and_same_stage_resume_is_stable():
    first, second = stages()
    with pytest.raises(ValueError, match='requires --resume'):
        validate_training_resume(second)
    with pytest.raises(ValueError, match='outside'):
        validate_training_resume(second, first, 99999)
    with pytest.raises(ValueError, match='boundary'):
        validate_training_resume(second, first, 100001)
    validate_training_resume(second, first, 100000)
    validate_training_resume(second, second, 140000)
    changed = copy.deepcopy(second)
    changed['optim']['semantic_lr'] *= 2
    with pytest.raises(ValueError, match='schedule semantics'):
        validate_training_resume(changed, second, 140000)
    changed = copy.deepcopy(second)
    changed['optim']['max_updates'] += 1
    with pytest.raises(ValueError, match='schedule semantics'):
        validate_training_resume(changed, second, 140000)
    changed = copy.deepcopy(second)
    changed['data']['config'] = 'another_inventory.yaml'
    with pytest.raises(ValueError, match='data.config'):
        validate_training_resume(changed, first, 100000)
    changed = copy.deepcopy(second)
    changed['qwen_path'] = 'different_frozen_base'
    with pytest.raises(ValueError, match='frozen base'):
        validate_training_resume(changed, first, 100000)


def test_resume_before_kernel_options_preserves_old_backend():
    first, _ = stages()
    saved = copy.deepcopy(first)
    del saved['model']['attention_backend'], saved['model']['fused_kernels']
    validate_training_resume(first, saved, 123)
    changed = copy.deepcopy(first)
    changed['model']['attention_backend'] = 'flash'
    with pytest.raises(ValueError, match='model'):
        validate_training_resume(changed, saved, 123)


def test_stage_transition_preserves_adam_and_restarts_both_schedules(tmp_path):
    first, second = stages()
    model = tiny('lora')
    optimizer = make_optimizer(model, first['optim'])
    loss, _ = model(batch(), forced_modes=torch.tensor([0, 2]))
    loss.backward()
    optimizer.step()
    acc = SimpleNamespace(num_processes=1, is_main_process=True, unwrap_model=lambda x: x,
                          wait_for_everyone=lambda: None)
    state = dict(cursor=[3, 17], valid_frames=123456, audio_seconds=1316.864, samples=90)
    save_checkpoint(model, optimizer, first, 100000, acc, tmp_path, state)
    resumed = tiny('lora')
    resumed_optimizer = make_optimizer(resumed, second['optim'])
    saved = load_checkpoint(tmp_path, resumed, resumed_optimizer, expected_config=second, world_size=1)
    assert saved['data_state'] == state
    for left, right in zip(optimizer.state.values(), resumed_optimizer.state.values()):
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
    set_learning_rates(resumed_optimizer, second['optim'], 100000)
    assert [g['lr'] for g in resumed_optimizer.param_groups] == [1e-5, 2e-5]
    set_learning_rates(resumed_optimizer, second['optim'], 200000)
    assert [g['lr'] for g in resumed_optimizer.param_groups] == pytest.approx([5.5e-6, 1.1e-5])
    set_learning_rates(resumed_optimizer, second['optim'], 300000)
    assert [g['lr'] for g in resumed_optimizer.param_groups] == pytest.approx([1e-6, 2e-6])
    with pytest.raises(ValueError, match='world size'):
        load_checkpoint(tmp_path, resumed, resumed_optimizer, expected_config=second, world_size=4)


def test_controller_resumes_incomplete_stage_and_skips_completed_stages(tmp_path):
    configs = stages()
    for i, cfg in enumerate(configs, 1):
        cfg['output_dir'] = str(tmp_path / f'stage{i}')
    planned = plan_stages(configs, resume=False, num_processes=4)
    assert planned[0]['resume'] is None
    assert planned[1]['resume'] == str(tmp_path / 'stage1/latest.json')
    for cfg, update in zip(configs, (100000, 140000)):
        out = Path(cfg['output_dir'])
        out.mkdir()
        (out / 'model.pt').write_bytes(b'pointer fixture only')
        (out / 'latest.json').write_text(json.dumps(dict(checkpoint='model.pt', update=update)))
        (out / 'config.json').write_text(json.dumps(cfg))
        (out / 'runtime.json').write_text(json.dumps(dict(world_size=4)))
    with pytest.raises(FileExistsError):
        plan_stages(configs, resume=False, num_processes=4)
    planned = plan_stages(configs, resume=True, num_processes=4)
    assert planned[0]['skip'] and not planned[1]['skip']
    assert planned[1]['resume'] == str(tmp_path / 'stage2/latest.json')
    with pytest.raises(ValueError, match='processes'):
        plan_stages(configs, resume=True, num_processes=1)
