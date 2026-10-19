"""Behavioral tests of causality, condition isolation, optimization and persistence."""
import copy
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from enhance_transfusion.config import DEFAULTS, merge, validate
from enhance_transfusion.layers import QwenSpec, attention
from enhance_transfusion.model import Transfusion, load_timuse_lora, sample_modes, valid_mask
from enhance_transfusion.runtime import (make_optimizer, set_learning_rates, save_checkpoint,
    load_checkpoint, export_checkpoint)


def tiny(semantic='full', acoustic='full', checkpointing=False, *, layout='prefix',
         use_noisy_mel=True, semantic_fm_grad=True):
    torch.manual_seed(41)
    spec = QwenSpec(hidden_size=24, intermediate_size=48, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    model = Transfusion(spec, codebook_size=8, mel_dim=4, gradient_checkpointing=checkpointing,
                        noisy_mel_layout=layout, use_noisy_mel=use_noisy_mel,
                        semantic_fm_grad=semantic_fm_grad)
    model.configure_training({'semantic_mode': semantic, 'acoustic_mode': acoustic,
                              'lora_rank': 2, 'lora_alpha': 4, 'lora_dropout': 0.0})
    return model


def batch():
    torch.manual_seed(12)
    return {'condition': torch.randn(2, 3, 24), 'condition_mask': torch.tensor([[1, 1, 0], [1, 1, 1]]).bool(),
            'codes': torch.tensor([[0, 2, 3, 7], [4, 0, 1, 3]]), 'code_lengths': torch.tensor([3, 4]),
            'clean_mel': torch.randn(2, 7, 4), 'noisy_mel': torch.randn(2, 7, 4),
            'mel_lengths': torch.tensor([5, 7]), 'token_caps': torch.tensor([5, 6])}


@pytest.mark.parametrize('semantic,acoustic', [('full', 'full'), ('lora', 'full'), ('full', 'lora'), ('lora', 'lora')])
def test_all_modes_and_branch_training(semantic, acoustic):
    model, data = tiny(semantic, acoustic, checkpointing=True), batch()
    for mode in range(3):
        model.zero_grad(set_to_none=True)
        loss, metrics = model(data, forced_modes=torch.full((2,), mode))
        loss.backward()
        assert loss.isfinite()
        for name, group in model.named_branch_parameters().items():
            assert any(p.grad is not None and p.grad.isfinite().all() for _, p in group), name
        assert metrics['modes'].eq(mode).all()
        if semantic == 'lora':
            assert model.semantic.layers[0].self_attn.q_proj.base.weight.grad is None
            assert model.semantic.layers[0].self_attn.q_proj.lora_b.grad is not None


def test_flow_gradient_into_semantic_and_condition():
    model, data = tiny(), batch()
    data['condition'].requires_grad_(True)
    _, _, context = model.ntp(data['condition'], data['condition_mask'], data['codes'], data['code_lengths'])
    model.velocity(data['clean_mel'], data['noisy_mel'], torch.tensor([.2, .8]), context,
                   valid_mask(data['mel_lengths'], 7)).square().mean().backward()
    assert data['condition'].grad.abs().sum() > 0
    assert model.semantic.layers[0].self_attn.k_proj.weight.grad.abs().sum() > 0
    assert model.s3_embedding.weight.grad.abs().sum() > 0
    assert model.s3_head.weight.grad is None  # Discrete output head is trained by NTP.
    assert model.mel_in.weight.grad is not None
    assert model.acoustic.layers[0].self_attn.q_proj.weight.grad is not None


def test_semantic_causality_and_padding():
    model, data = tiny().eval(), batch()
    prefix, pmask = model.pack_prefix(data['condition'], data['condition_mask'])
    codes = data['codes']
    x = torch.cat((prefix, model.s3_embedding(codes)), dim=1)
    mask = torch.cat((pmask, valid_mask(data['code_lengths'], codes.shape[1])), dim=1)
    before, _ = model.semantic_forward(x, mask)
    changed = x.clone()
    changed[:, -2:] = torch.randn_like(changed[:, -2:]) * 10
    changed[0, 2] = 100  # masked Whisper padding
    after, _ = model.semantic_forward(changed, mask)
    keep = mask[:, :x.shape[1]-2]
    torch.testing.assert_close(before[:, :x.shape[1]-2][keep], after[:, :x.shape[1]-2][keep])
    # The changed padding query itself is irrelevant; compare only valid queries.


def test_cfg_cannot_read_s3_but_keeps_noisy_mel():
    model, data = tiny().eval(), batch()
    _, _, ca = model.ntp(data['condition'], data['condition_mask'], data['codes'], data['code_lengths'])
    _, _, cb = model.ntp(data['condition'], data['condition_mask'], (data['codes'] + 2) % 8, data['code_lengths'])
    mask = valid_mask(data['mel_lengths'], 7)
    def run(ctx, noisy):
        return model.velocity(data['clean_mel'], noisy, torch.tensor([.5, .5]), ctx, mask, torch.ones(2).bool())
    torch.testing.assert_close(run(ca, data['noisy_mel']), run(cb, data['noisy_mel']), rtol=0, atol=0)
    assert not torch.allclose(run(ca, data['noisy_mel']), run(ca, data['noisy_mel'] + 1))


def test_predicted_fm_has_no_gt_token_dependency():
    model, data = tiny().eval(), batch()
    torch.manual_seed(1)
    _, first = model(data, forced_modes=torch.ones(2).long())
    data['codes'] = (data['codes'] + 1) % 8
    torch.manual_seed(1)
    _, second = model(data, forced_modes=torch.ones(2).long())
    torch.testing.assert_close(first['fm_loss'], second['fm_loss'], rtol=0, atol=0)
    assert first['ntp_loss'] != second['ntp_loss']


def test_cached_ar_matches_full_history():
    model, data = tiny().eval(), batch()
    condition, cmask = data['condition'][1:], data['condition_mask'][1:]
    generated, lengths, context, _ = model.generate(condition, cmask, torch.tensor([6]))
    prefix, pmask = model.pack_prefix(condition, cmask)
    history = []
    for _ in range(6):
        codes = torch.tensor([history], dtype=torch.long)
        x = torch.cat((prefix, model.s3_embedding(codes)), dim=1)
        mask = F.pad(pmask, (0, len(history)), value=True)
        hidden, _ = model.semantic_forward(x, mask)
        token = int(model.s3_head(hidden[:, -1]).argmax(-1))
        if token == 8:
            break
        history.append(token)
    assert generated[0, :int(lengths[0])].tolist() == history
    assert int(context.mask.sum()) == int(pmask.sum()) + len(history)


def test_probabilities_and_mixed_batch():
    torch.manual_seed(0)
    modes = sample_modes(100000, .2, .2, 'cpu')
    for mode, expected in enumerate((.6, .2, .2)):
        assert abs(float((modes == mode).float().mean()) - expected) < .01
    with pytest.raises(ValueError):
        sample_modes(1, .8, .3, 'cpu')
    model, data = tiny(), batch()
    loss, _ = model(data, forced_modes=torch.tensor([0, 1]))
    loss.backward()
    assert loss.isfinite()


def test_independent_lr_and_checkpoint(tmp_path):
    model = tiny('lora')
    cfg = copy.deepcopy(DEFAULTS)
    cfg['model']['noisy_mel_layout'] = 'prefix'
    optimizer = make_optimizer(model, cfg['optim'])
    set_learning_rates(optimizer, cfg['optim'], 100)
    assert optimizer.param_groups[1]['lr'] == 2 * optimizer.param_groups[0]['lr']
    loss, _ = model(batch(), forced_modes=torch.tensor([0, 2]))
    loss.backward()
    optimizer.step()
    acc = SimpleNamespace(num_processes=1, is_main_process=True, unwrap_model=lambda x: x, wait_for_everyone=lambda: None)
    path = save_checkpoint(model, optimizer, cfg, 101, acc, tmp_path)
    copy_model = tiny('lora')
    copy_optimizer = make_optimizer(copy_model, cfg['optim'])
    restored = load_checkpoint(tmp_path, copy_model, copy_optimizer)
    assert restored['update'] == 101
    for a, b in zip(model.parameters(), copy_model.parameters()):
        torch.testing.assert_close(a, b)
    for a, b in zip(optimizer.param_groups, copy_optimizer.param_groups):
        assert a['lr'] == b['lr']
    export_checkpoint(path, tmp_path / 'inference.pt')
    load_checkpoint(tmp_path / 'inference.pt', copy_model)
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / 'inference.pt', copy_model, copy_optimizer)


def test_strict_pretrained_loading(tmp_path):
    from safetensors.torch import save_file
    source = tiny()
    weights = {'model.' + name: value for name, value in source.semantic.state_dict().items()}
    weights['model.embed_tokens.weight'] = torch.randn(20, 24)
    save_file(weights, str(tmp_path / 'model.safetensors'))
    target = tiny()
    target.load_qwen(tmp_path)
    for left, right in zip(target.semantic.parameters(), target.acoustic.parameters()):
        torch.testing.assert_close(left, right)
        assert left.data_ptr() != right.data_ptr()
    weights.pop('model.layers.0.self_attn.q_norm.weight')
    save_file(weights, str(tmp_path / 'model.safetensors'))
    with pytest.raises(ValueError, match='Missing Qwen'):
        target.load_qwen(tmp_path)


def test_scalar_cfg_zero_and_wave_stitch():
    from enhance_transfusion.inference import chunk_starts, stitch
    starts = chunk_starts(1010, 1000, 100)
    assert starts == [0, 900]
    torch.testing.assert_close(stitch([torch.ones(1000), torch.ones(110)], starts, 1010), torch.ones(1010))
    model, data = tiny().eval(), batch()
    _, _, context = model.ntp(data['condition'], data['condition_mask'], data['codes'], data['code_lengths'])
    result = model.sample_mel(data['noisy_mel'], data['mel_lengths'], context, steps=2, cfg_strength=0)
    assert result.isfinite().all()
    assert result[0, 5:].eq(0).all()


def test_generation_adapter_merge_is_temporary_and_refreshes():
    from enhance_transfusion.layers import LoRALinear, merged_lora_weights
    model = tiny('lora').eval()
    module = next(x for x in model.semantic.modules() if isinstance(x, LoRALinear))
    torch.nn.init.normal_(module.lora_b, std=.1)
    x = torch.randn(2, 5, module.base.in_features)
    for _ in range(2):
        with torch.no_grad():
            expected = module(x)
            with merged_lora_weights(model.semantic):
                torch.testing.assert_close(module(x), expected, rtol=2e-5, atol=2e-6)
            assert module.merged_weight is None
            module.lora_b.add_(.03)
    module.train()
    module(x).sum().backward()
    assert module.lora_b.grad is not None


def test_timuse_lora_import_maps_only_dream_adapters(tmp_path):
    from enhance_transfusion.layers import LoRALinear, set_branch_mode

    class FakeBranch(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = torch.nn.Module()
            layers = []
            for _ in range(28):
                layer = torch.nn.Module()
                layer.self_attn = torch.nn.Module()
                layer.mlp = torch.nn.Module()
                for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                    setattr(layer.self_attn, name, torch.nn.Linear(4, 4, bias=False))
                for name in ('gate_proj', 'up_proj', 'down_proj'):
                    setattr(layer.mlp, name, torch.nn.Linear(4, 4, bias=False))
                layers.append(layer)
            self.decoder.layers = torch.nn.ModuleList(layers)

        @property
        def layers(self):
            return self.decoder.layers

    branch = FakeBranch()
    set_branch_mode(branch, 'lora', rank=2, alpha=4, dropout=0.0)
    source = {}
    for index, layer in enumerate(branch.layers):
        for block, projections in (('self_attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
                                   ('mlp', ('gate_proj', 'up_proj', 'down_proj'))):
            for projection in projections:
                module = getattr(getattr(layer, block), projection)
                for letter, value in (('A', module.lora_a), ('B', module.lora_b)):
                    source[
                        f'model.base_model.model.model.layers.{index}.{block}.{projection}.'
                        f'lora_{letter}.default.weight'
                    ] = torch.full_like(value, index + (1 if letter == 'A' else 2))
    source['condition_encoder.output_norm.weight'] = torch.ones(4)
    path = tmp_path / 'timuse.pt'
    torch.save({'model_trainable': source}, path)

    info = load_timuse_lora(branch, path)
    assert info['adapters'] == 28 * 7
    assert info['ignored_tensors'] == 1
    for name, module in branch.named_modules():
        if isinstance(module, LoRALinear):
            assert module.lora_a.requires_grad and module.lora_b.requires_grad
            assert module.lora_a.unique().numel() == 1
            assert module.lora_b.unique().numel() == 1


@pytest.mark.parametrize('use_noisy_mel', [True, False])
def test_prefix_layout_and_flow_only_loss(use_noisy_mel):
    model, data = tiny(use_noisy_mel=use_noisy_mel).eval(), batch()
    seen = {}
    def acoustic_input(module, inputs):
        seen['acoustic'] = inputs[0].detach().clone()
    def regression_input(module, inputs):
        seen['regression_length'] = inputs[0].shape[1]
    handles = [model.acoustic.layers[0].input_layernorm.register_forward_pre_hook(acoustic_input),
               model.mel_out.register_forward_pre_hook(regression_input)]
    # NTP is deterministic in eval mode: reproduce the exact flow random draw.
    torch.manual_seed(19)
    time = torch.rand(2)
    noise = torch.randn_like(data['clean_mel'])
    state = (1 - time[:, None, None]) * noise + time[:, None, None] * data['clean_mel']
    torch.manual_seed(19)
    _, metrics = model(data, forced_modes=torch.zeros(2).long())
    assert seen['acoustic'].shape[1] == (14 if use_noisy_mel else 7)
    assert seen['regression_length'] == 7
    if use_noisy_mel:
        torch.testing.assert_close(seen['acoustic'][:, :7], model.mel_in(data['noisy_mel']))
    torch.testing.assert_close(seen['acoustic'][:, -7:], model.mel_in(state) + model.time_embedding(time)[:, None])
    _, _, context = model.ntp(data['condition'], data['condition_mask'], data['codes'], data['code_lengths'])
    mask = valid_mask(data['mel_lengths'], 7)
    velocity = model.velocity(state, data['noisy_mel'], time, context, mask)
    expected = ((velocity - (data['clean_mel'] - noise)).square().mean(-1) * mask).sum(1) / mask.sum(1)
    torch.testing.assert_close(metrics['fm_per_sample'], expected)
    torch.testing.assert_close(metrics['fm_loss'], expected.mean())
    for handle in handles:
        handle.remove()


def test_disabling_noisy_mel_preserves_s3_and_whisper_context():
    model, data = tiny(use_noisy_mel=False).eval(), batch()
    def context(condition, codes):
        return model.ntp(condition, data['condition_mask'], codes, data['code_lengths'])[2]
    original = context(data['condition'], data['codes'])
    different_s3 = context(data['condition'], (data['codes'] + 2) % 8)
    different_whisper = context(data['condition'] + 1, data['codes'])
    mask = valid_mask(data['mel_lengths'], 7)
    def run(ctx, noisy, drop=False):
        return model.velocity(data['clean_mel'], noisy, torch.tensor([.3, .7]), ctx, mask,
                              torch.full((2,), drop))
    reference = run(original, data['noisy_mel'])
    # Even invalid values are harmless: disabled noisy Mel is never projected.
    torch.testing.assert_close(reference, run(original, torch.full_like(data['noisy_mel'], float('nan'))), rtol=0, atol=0)
    assert not torch.allclose(reference, run(different_s3, data['noisy_mel']))
    assert not torch.allclose(reference, run(different_whisper, data['noisy_mel']))
    # Only the separate CFG switch drops S3. Whisper/BOS remains visible.
    torch.testing.assert_close(run(original, data['noisy_mel'], True),
                               run(different_s3, data['noisy_mel'], True), rtol=0, atol=0)
    assert not torch.allclose(run(original, data['noisy_mel'], True),
                              run(different_whisper, data['noisy_mel'], True))
    loss, _ = model(data, forced_modes=torch.tensor([0, 2]))
    loss.backward()
    assert model.s3_head.weight.grad.abs().sum() > 0
    assert model.mel_in.weight.grad.abs().sum() > 0


def test_prefix_padding_and_condition_gradients():
    model, data = tiny().eval(), batch()
    _, _, context = model.ntp(data['condition'], data['condition_mask'], data['codes'], data['code_lengths'])
    noisy = data['noisy_mel'].clone().requires_grad_()
    state, time = data['clean_mel'], torch.tensor([.3, .7])
    mask = valid_mask(data['mel_lengths'], 7)
    out = model.velocity(state, noisy, time, context, mask)
    out[mask].square().mean().backward()
    assert noisy.grad[mask].abs().sum() > 0
    assert noisy.grad[~mask].eq(0).all()
    changed_state, changed_noisy = state.clone(), noisy.detach().clone()
    changed_state[~mask], changed_noisy[~mask] = 1000, -1000
    changed = model.velocity(changed_state, changed_noisy, time, context, mask)
    torch.testing.assert_close(changed[mask], out[mask])
    # Short sample alone versus padded batch: padding between prefix and flow
    # must not shift the valid flow's RoPE positions.
    short = model.velocity(state[:1, :5], noisy[:1, :5], time[:1],
                           context.select(torch.tensor([0])), mask[:1, :5])
    torch.testing.assert_close(short[0], out[0, :5], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize('use_noisy_mel', [True, False])
def test_ode_updates_only_gaussian_flow_and_keeps_observed_mel(monkeypatch, use_noisy_mel):
    model, data = tiny(use_noisy_mel=use_noisy_mel), batch()
    original_noisy = data['noisy_mel'].clone()
    initial = torch.randn(original_noisy.shape, generator=torch.Generator().manual_seed(31))
    calls = []
    def velocity(state, noisy, time, context, mask, drop=None):
        index = len(calls)
        torch.testing.assert_close(noisy, original_noisy, rtol=0, atol=0)
        torch.testing.assert_close(state, initial + index / 4, rtol=0, atol=1e-6)
        assert state.shape == original_noisy.shape
        calls.append(time.clone())
        return torch.ones_like(state)
    monkeypatch.setattr(model, 'velocity', velocity)
    output = model.sample_mel(data['noisy_mel'], data['mel_lengths'], None, steps=4, cfg_strength=0, seed=31)
    mask = valid_mask(data['mel_lengths'], 7)
    torch.testing.assert_close(output[mask], (initial + 1)[mask], rtol=0, atol=1e-6)
    assert len(calls) == 4
    torch.testing.assert_close(data['noisy_mel'], original_noisy, rtol=0, atol=0)


def test_legacy_checkpoint_and_layout_mismatch(tmp_path):
    from enhance_transfusion.runtime import training_state
    legacy = tiny(layout='concat', semantic_fm_grad=False)
    cfg = copy.deepcopy(DEFAULTS)
    cfg['model'].pop('noisy_mel_layout')  # An actual pre-prefix checkpoint config.
    cfg['model'].pop('semantic_fm_grad')
    path = tmp_path / 'legacy.pt'
    torch.save({'format': 'qwen3_transfusion_inference_v1', 'config': cfg,
                'model': training_state(legacy), 'update': 0}, path)
    restored = tiny(layout='concat', semantic_fm_grad=False)
    load_checkpoint(path, restored)
    for a, b in zip(legacy.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match='layout/use_noisy_mel mismatch'):
        load_checkpoint(path, tiny(semantic_fm_grad=False))
    with pytest.raises(ValueError, match='semantic_fm_grad mismatch'):
        load_checkpoint(path, tiny(layout='concat'))
    # Prefix on/off has identical parameter shapes, but different conditioning
    # semantics: strict loading must still refuse a silently changed switch.
    cfg['model']['noisy_mel_layout'] = 'prefix'
    cfg['model']['semantic_fm_grad'] = True
    torch.save({'format': 'qwen3_transfusion_inference_v1', 'config': cfg,
                'model': training_state(tiny()), 'update': 0}, path)
    with pytest.raises(ValueError, match='layout/use_noisy_mel mismatch'):
        load_checkpoint(path, tiny(use_noisy_mel=False))


def test_layout_config_compatibility():
    from enhance_transfusion.config import load_config, ROOT
    legacy = load_config(ROOT / 'configs/transfusion/qwen3_06b.yaml')
    prefix = load_config(ROOT / 'configs/transfusion/qwen3_06b_prefix.yaml')
    no_noisy = load_config(ROOT / 'configs/transfusion/qwen3_06b_prefix_no_noisy.yaml')
    assert legacy['model']['noisy_mel_layout'] == 'concat'
    assert not legacy['model']['semantic_fm_grad']
    assert prefix['model']['semantic_fm_grad'] and no_noisy['model']['semantic_fm_grad']
    assert prefix['model']['noisy_mel_layout'] == no_noisy['model']['noisy_mel_layout'] == 'prefix'
    no_noisy['model']['use_noisy_mel'] = True
    no_noisy['output_dir'] = prefix['output_dir']
    assert no_noisy == prefix
    with pytest.raises(ValueError, match='noisy_mel_layout'):
        validate(merge(DEFAULTS, {'model': {'noisy_mel_layout': 'add'}}))


@pytest.mark.parametrize('mode', [0, 1, 2])
@pytest.mark.parametrize('semantic', ['full', 'lora'])
@pytest.mark.parametrize('use_noisy_mel', [True, False])
def test_fm_only_updates_semantic_in_all_modes(mode, semantic, use_noisy_mel):
    model = tiny(semantic, checkpointing=True, use_noisy_mel=use_noisy_mel)
    data = batch()
    data['condition'].requires_grad_()
    # Force several generated codes, so predicted conditioning must replay the
    # actual generated tokens rather than merely the Whisper/BOS prefix.
    model.s3_head.weight.data.zero_()
    projection = model.semantic.layers[0].self_attn.k_proj
    weight = projection.weight if semantic == 'full' else projection.lora_b
    before = weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    loss, metrics = model(data, forced_modes=torch.full((2,), mode), ntp_weight=0)
    loss.backward()
    assert weight.grad.isfinite().all() and weight.grad.abs().sum() > 0
    assert data['condition'].grad.isfinite().all() and data['condition'].grad.abs().sum() > 0
    assert model.s3_head.weight.grad.eq(0).all()
    if mode == 1:
        assert torch.equal(metrics['generated_lengths'], data['token_caps'])
        assert model.s3_embedding.weight.grad[0].abs().sum() > 0
    elif mode == 2:
        # CFG hides all S3 codes, but FM still trains visible Whisper/BOS K/V.
        assert model.s3_embedding.weight.grad[:8].eq(0).all()
        assert model.s3_embedding.weight.grad[8].abs().sum() > 0
    optimizer.step()
    assert not torch.equal(weight, before)


def test_predicted_fm_gradient_is_independent_of_gt():
    model, data = tiny().eval(), batch()
    model.s3_head.weight.data.zero_()
    gradients = []
    for shift in (0, 1):
        model.zero_grad(set_to_none=True)
        changed = dict(data, codes=(data['codes'] + shift) % 8)
        torch.manual_seed(7)
        loss, _ = model(changed, forced_modes=torch.ones(2).long(), ntp_weight=0)
        loss.backward()
        gradients.append(model.semantic.layers[0].self_attn.k_proj.weight.grad.clone())
    assert gradients[0].abs().sum() > 0
    torch.testing.assert_close(*gradients, rtol=0, atol=0)


@pytest.mark.parametrize('drop,use_noisy_mel', [(False, True), (False, False), (True, True)])
def test_split_branches_match_joint_mot_forward_and_gradients(drop, use_noisy_mel):
    """YuE2-style per-type QKV in one attention must match our split execution."""
    from enhance_transfusion.layers import rotary_factors
    from enhance_transfusion.model import positions_from_mask
    model, data = tiny(use_noisy_mel=use_noisy_mel).eval(), batch()
    reference = copy.deepcopy(model)
    context = model.encode_semantics(data['condition'], data['condition_mask'], data['codes'], data['code_lengths'])[1]
    mel_mask = valid_mask(data['mel_lengths'], 7)
    time = torch.tensor([.3, .7])
    actual = model.velocity(data['clean_mel'], data['noisy_mel'], time, context,
                            mel_mask, torch.full((2,), drop))
    prefix, pmask = reference.pack_prefix(data['condition'], data['condition_mask'])
    sem = torch.cat((prefix, reference.s3_embedding(data['codes'])), 1)
    smask = torch.cat((pmask, valid_mask(data['code_lengths'], 4)), 1)
    acoustic = reference.mel_in(data['clean_mel']) + reference.time_embedding(time)[:, None]
    amask = mel_mask
    if use_noisy_mel:
        acoustic = torch.cat((reference.mel_in(data['noisy_mel']), acoustic), 1)
        amask = torch.cat((mel_mask, mel_mask), 1)
    sp = positions_from_mask(smask)
    ap = smask.sum(1)[:, None] + positions_from_mask(amask)
    positions = rotary_factors(torch.cat((sp, ap), 1), model.spec.head_dim, model.spec.rope_theta, sem.dtype)
    spos = tuple(p[:, :, :sem.shape[1]] for p in positions)
    apos = tuple(p[:, :, sem.shape[1]:] for p in positions)
    slen, alen = sem.shape[1], acoustic.shape[1]
    mask = torch.zeros(2, 1, slen + alen, slen + alen, dtype=torch.bool)
    mask[:, :, :slen, :slen] = torch.ones(slen, slen).bool().tril()[None, None] & smask[:, None, None]
    visible = F.pad(pmask, (0, 4)) if drop else smask
    mask[:, :, slen:, :] = torch.cat((visible, amask), 1)[:, None, None]
    for ar, nar in zip(reference.semantic.layers, reference.acoustic.layers):
        aq, ak, av = ar.self_attn.project(ar.input_layernorm(sem), spos)
        nq, nk, nv = nar.self_attn.project(nar.input_layernorm(acoustic), apos)
        attended = attention(torch.cat((aq, nq), 2), torch.cat((ak, nk), 2), torch.cat((av, nv), 2), mask)
        sem = sem + ar.self_attn.output(attended[:, :, :slen])
        acoustic = acoustic + nar.self_attn.output(attended[:, :, slen:])
        sem = sem + ar.mlp(ar.post_attention_layernorm(sem))
        acoustic = acoustic + nar.mlp(nar.post_attention_layernorm(acoustic))
    expected = reference.mel_out(reference.acoustic.norm(acoustic[:, -7:]))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    actual[mel_mask].square().mean().backward()
    expected[mel_mask].square().mean().backward()
    for (name, parameter), (_, other) in zip(model.named_parameters(), reference.named_parameters()):
        # A blocked route in the joint reference may produce explicit zeros.
        left = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
        right = other.grad if other.grad is not None else torch.zeros_like(other)
        torch.testing.assert_close(left, right, rtol=3e-5, atol=1e-6, msg=name)


def test_historical_detached_mode_can_still_be_reproduced():
    model, data = tiny(semantic_fm_grad=False), batch()
    data['condition'].requires_grad_()
    context = model.encode_semantics(data['condition'], data['condition_mask'], data['codes'], data['code_lengths'])[1]
    model.velocity(data['clean_mel'], data['noisy_mel'], torch.tensor([.2, .8]),
                   context, valid_mask(data['mel_lengths'], 7)).square().mean().backward()
    assert data['condition'].grad is None
    assert all(p.grad is None for _, p in model.named_branch_parameters()['semantic'])
