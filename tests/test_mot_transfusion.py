import torch
import pytest
from torch.nn import functional as F

from enhance_dream.mot_transfusion import MoTTransfusion, MoTTransfusionConfig


def _tiny_model(flow_mode="gaussian") -> MoTTransfusion:
    return MoTTransfusion(
        MoTTransfusionConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=128,
            s3_vocab_size=16,
            semantic_bos_token_id=63,
            flow_dim=6,
            flow_mode=flow_mode,
        )
    ).float()


def test_mot_transfusion_returns_ntp_and_flow_losses_and_backpropagates():
    torch.manual_seed(7)
    model = _tiny_model()
    target_tokens = torch.randint(0, 16, (2, 4))
    input_ids, labels, token_mask = model.prepare_semantic_teacher_forcing(target_tokens)
    target = torch.randn(2, 7, 6)

    output = model(
        semantic_input_ids=input_ids,
        semantic_labels=labels,
        semantic_attention_mask=token_mask,
        flow_target=target,
    )

    assert output.semantic_logits.shape == (2, 5, 16)
    assert output.flow_velocity.shape == (2, 7, 6)
    assert output.ntp_loss is not None and torch.isfinite(output.ntp_loss)
    assert output.flow_loss is not None and torch.isfinite(output.flow_loss)
    assert output.loss is not None and torch.isfinite(output.loss)
    output.loss.backward()
    assert model.semantic_branch.layers[0].self_attn.q_proj.weight.grad is not None
    assert model.acoustic_branch.layers[0].self_attn.q_proj.weight.grad is not None


def test_mot_transfusion_flow_sampler_uses_bidirectional_acoustic_path():
    torch.manual_seed(11)
    model = _tiny_model().eval()
    input_ids, _, token_mask = model.prepare_semantic_teacher_forcing(torch.tensor([[1, 2, 3]]))
    sample = model.sample_flow(
        semantic_input_ids=input_ids,
        semantic_attention_mask=token_mask,
        num_frames=4,
        steps=2,
    )
    assert sample.shape == (1, 4, 6)
    assert torch.isfinite(sample).all()


def test_causal_semantics_cannot_read_future_tokens_or_acoustic_target():
    torch.manual_seed(23)
    model = _tiny_model().eval()
    ids = torch.tensor([[63, 1, 2, 3]])
    state = torch.randn(1, 5, 6)
    base = model(semantic_input_ids=ids, flow_state=state, flow_time=torch.tensor(.4))
    changed = model(semantic_input_ids=ids, flow_state=state + 3, flow_time=torch.tensor(.7))
    torch.testing.assert_close(base.semantic_logits, changed.semantic_logits)
    ids[:, -1] = 9
    future = model(semantic_input_ids=ids, flow_state=state, flow_time=torch.tensor(.4))
    torch.testing.assert_close(base.semantic_logits[:, :-1], future.semantic_logits[:, :-1])
    # Acoustic queries can see even the last semantic token.
    assert not torch.allclose(base.flow_velocity[:, 0], future.flow_velocity[:, 0])
    state[:, -1] += 10
    acoustic_future = model(semantic_input_ids=ids, flow_state=state, flow_time=torch.tensor(.4))
    assert not torch.allclose(future.flow_velocity[:, 0], acoustic_future.flow_velocity[:, 0])


def test_padding_and_loss_alignment_and_flow_gradients():
    torch.manual_seed(29)
    model = _tiny_model()
    model.use_s3_io()
    ids, labels, mask = model.prepare_semantic_teacher_forcing(
        torch.tensor([[1, 2, 3, -1]]), torch.tensor([3]))
    condition = torch.randn(1, 3, 32)
    kwargs = dict(semantic_input_ids=ids, semantic_labels=labels, semantic_attention_mask=mask,
                  flow_target=torch.randn(1, 5, 6), flow_noise=torch.randn(1, 5, 6),
                  flow_time=torch.tensor([.5]), flow_attention_mask=torch.tensor([[1,1,1,0,0]]),
                  condition_embeds=condition, condition_mask=torch.tensor([[1,1,0]]),
                  noisy_flow_condition=torch.randn(1, 5, 6))
    out = model(**kwargs)
    torch.testing.assert_close(out.ntp_loss, F.cross_entropy(out.semantic_logits[:, :3].transpose(1,2), labels[:, 1:4]))
    expected = ((out.flow_velocity[:, :3].float() - (kwargs['flow_target']-kwargs['flow_noise'])[:, :3])**2).mean()
    torch.testing.assert_close(out.flow_loss, expected)
    # Padding must not leak via either attention or position numbering.
    kwargs['flow_target'][:, 3:] = 100
    kwargs['condition_embeds'][:, 2:] = 100
    kwargs['noisy_flow_condition'][:, 3:] = 100
    changed = model(**kwargs)
    torch.testing.assert_close(out.flow_loss, changed.flow_loss)
    torch.testing.assert_close(out.ntp_loss, changed.ntp_loss)
    out.flow_loss.backward()
    # Flow loss trains semantic K/V through attention without sampling discrete IDs.
    for branch in [model.semantic_branch, model.acoustic_branch]:
        grad = branch.layers[0].self_attn.k_proj.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_checkpointed_layers_match_gradients():
    import copy
    torch.manual_seed(31)
    eager = _tiny_model()
    eager.use_s3_io()
    checkpointed = copy.deepcopy(eager)
    checkpointed.gradient_checkpointing_enable()
    ids, labels, mask = eager.prepare_semantic_teacher_forcing(torch.tensor([[1, 2, 3]]))
    inputs = dict(semantic_input_ids=ids, semantic_labels=labels, semantic_attention_mask=mask,
                  flow_target=torch.randn(1, 4, 6), flow_noise=torch.randn(1, 4, 6),
                  flow_time=torch.tensor([.3]), noisy_flow_condition=torch.randn(1, 4, 6))
    eager(**inputs).loss.backward()
    checkpointed(**inputs).loss.backward()
    for (name, a), (_, b) in zip(eager.named_parameters(), checkpointed.named_parameters()):
        assert a.grad is not None, name
        torch.testing.assert_close(a.grad, b.grad)


def test_bridge_path_endpoints_velocity_and_no_second_condition():
    model = _tiny_model("noisy_bridge")
    model.use_s3_io()
    assert not hasattr(model, 'noisy_flow_proj')
    ids, labels, mask = model.prepare_semantic_teacher_forcing(torch.tensor([[1, 2], [2, 3]]))
    source, target = torch.randn(2, 4, 6), torch.randn(2, 4, 6)
    captured = []
    hook = model.flow_in.register_forward_pre_hook(lambda m, args: captured.append(args[0].detach().clone()))
    out = model(semantic_input_ids=ids, semantic_labels=labels, semantic_attention_mask=mask,
                flow_source=source, flow_target=target, flow_time=torch.tensor([0., 1.]))
    hook.remove()
    torch.testing.assert_close(captured[0][0], source[0])
    torch.testing.assert_close(captured[0][1], target[1])
    torch.testing.assert_close(out.flow_loss, (out.flow_velocity-(target-source)).square().mean())
    out.loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    # The target must never be accepted through a second condition/noise path.
    with pytest.raises(ValueError, match='without noise or additive'):
        model(semantic_input_ids=ids, flow_target=target, flow_source=source, noisy_flow_condition=target)
    with pytest.raises(ValueError, match='aligned degraded'):
        model(semantic_input_ids=ids, flow_target=target)


def test_bridge_sampler_starts_at_noisy_mel_and_only_integrates_velocity(monkeypatch):
    from types import SimpleNamespace
    model = _tiny_model("noisy_bridge").eval()
    source = torch.randn(1, 4, 6)
    original = source.clone()
    calls = []
    def field(**kwargs):
        assert kwargs.get('noisy_flow_condition') is None
        assert kwargs.get('flow_source') is None
        assert kwargs.get('flow_target') is None
        calls.append(kwargs['flow_state'].clone())
        return SimpleNamespace(flow_velocity=torch.full_like(kwargs['flow_state'], .25))
    monkeypatch.setattr(model, 'forward', field)
    result = model.sample_flow(semantic_input_ids=torch.tensor([[63, 1]]), num_frames=4,
                               steps=4, flow_source=source)
    torch.testing.assert_close(calls[0], original)
    torch.testing.assert_close(result, original+.25)
    torch.testing.assert_close(source, original)
    assert len(calls) == 8  # Midpoint, two field evaluations per integration step.
    with pytest.raises(ValueError, match='initial flow_source'):
        model.sample_flow(semantic_input_ids=torch.tensor([[63, 1]]), num_frames=4)


def test_bridge_identity_pairs_have_zero_target_velocity():
    model = _tiny_model('noisy_bridge')
    torch.nn.init.zeros_(model.flow_out.weight)
    source = torch.randn(1, 4, 6)
    out = model(semantic_input_ids=torch.tensor([[63, 1]]), flow_source=source,
                flow_target=source.clone(), flow_time=torch.tensor([.37]))
    assert out.flow_loss.item() == 0
