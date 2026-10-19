"""Numerical and backward checks on the actual Ascend attention backend."""
import copy

import pytest
import torch

from enhance_dream.device import npu_available
from enhance_transfusion.layers import attention
from enhance_transfusion.model import valid_mask
from test_transfusion import tiny, batch

pytestmark = pytest.mark.skipif(not npu_available(), reason='Allocated Ascend runtime required')


@pytest.mark.parametrize('length', [512, 1109])
def test_incremental_attention_with_strided_cache_and_padding(length):
    q = torch.randn(2, 16, 1, 128, device='npu', dtype=torch.bfloat16)
    k, v = [torch.randn(2, 8, 1152, 128, device='npu', dtype=torch.bfloat16)[:, :, :length]
            for _ in range(2)]
    mask = torch.ones(2, 1, 1, length, dtype=torch.bool, device='npu')
    mask[0, :, :, 32:36] = False
    mask[1, :, :, -17:] = False
    with torch.no_grad():
        expected = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(2, 1),
                                                                    v.repeat_interleave(2, 1), attn_mask=mask)
        actual = attention(q, k, v, mask)
    torch.testing.assert_close(actual.float(), expected.float(), atol=.004, rtol=.02)


def test_bf16_nonzero_lora_merge_on_npu():
    from enhance_transfusion.layers import LoRALinear, merged_lora_weights
    torch.manual_seed(8)
    module = LoRALinear(torch.nn.Linear(128, 256, bias=False).to('npu', dtype=torch.bfloat16),
                        rank=16, alpha=32, dropout=0).eval()
    torch.nn.init.normal_(module.lora_b, std=.025)
    x = torch.randn(2, 17, 128, device='npu')
    before = module.base.weight.detach().clone()
    with torch.no_grad(), torch.autocast('npu', dtype=torch.bfloat16):
        reference = module(x)
        with merged_lora_weights(module):
            actual = module(x)
        torch.testing.assert_close(actual.float(), reference.float(), atol=.016, rtol=.016)
    torch.testing.assert_close(module.base.weight, before, rtol=0, atol=0)
    assert module.merged_weight is None


def test_incremental_ar_cache_matches_full_history_on_npu():
    from enhance_transfusion.layers import QwenSpec
    from enhance_transfusion.model import Transfusion
    spec = QwenSpec(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=128)
    model = Transfusion(spec, codebook_size=8, mel_dim=4).to('npu').eval()
    model.s3_head.weight.data.zero_()  # Deterministically emit code 0, exercise every cached step.
    condition = torch.randn(2, 3, 32, device='npu', dtype=torch.bfloat16)
    seen_dtypes = []
    hook = model.semantic.layers[0].input_layernorm.register_forward_pre_hook(
        lambda module, inputs: seen_dtypes.append(inputs[0].dtype))
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], device='npu', dtype=torch.bool)
    with torch.no_grad(), torch.autocast('npu', dtype=torch.bfloat16):
        codes, lengths, cached, _ = model.generate(condition, mask, torch.tensor([4, 4], device='npu'))
        prefix, pmask = model.pack_prefix(condition, mask)
        x = torch.cat((prefix, model.s3_embedding(codes).to(prefix.dtype)), 1)
        full_mask = torch.cat((pmask, torch.ones(2, 4, device='npu', dtype=torch.bool)), 1)
        _, full = model.semantic_forward(x, full_mask)
    hook.remove()
    assert set(seen_dtypes) == {torch.bfloat16}
    assert lengths.eq(4).all()
    assert torch.equal(cached.mask, full_mask)
    for (ck, cv), (fk, fv) in zip(cached.kv, full):
        # Packing deliberately skips invalid queries. Their later-layer K/V
        # are unspecified and masked for every consumer, including the cache.
        selected = full_mask[:, None, :, None].expand_as(ck)
        torch.testing.assert_close(ck[selected].float(), fk[selected].float(), atol=.03, rtol=.03)
        torch.testing.assert_close(cv[selected].float(), fv[selected].float(), atol=.03, rtol=.03)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_npu_gqa_attention_matches_cpu_forward_backward(dtype):
    torch.manual_seed(9)
    shapes = [(2, 4, 17, 128), (2, 2, 29, 128), (2, 2, 29, 128)]
    cpu = [torch.randn(s).to(dtype).float().requires_grad_() for s in shapes]
    npu = [x.detach().to('npu', dtype=dtype).requires_grad_() for x in cpu]
    mask = torch.ones(2, 1, 1, 29, dtype=torch.bool)
    mask[0, :, :, -7:] = False
    reference = attention(*cpu, mask)
    actual = attention(*npu, mask.to('npu'))
    reference.square().mean().backward()
    actual.float().square().mean().backward()
    tol = 0.012 if dtype == torch.bfloat16 else 3e-4
    torch.testing.assert_close(actual.float().cpu(), reference, atol=tol, rtol=tol)
    for a, b in zip(cpu, npu):
        torch.testing.assert_close(b.grad.float().cpu(), a.grad, atol=tol / 100, rtol=tol * 3)


@pytest.mark.parametrize('layout,use_noisy_mel', [('prefix', True), ('prefix', False), ('concat', True)])
def test_npu_model_ntp_flow_and_joint_gradients(layout, use_noisy_mel):
    cpu = tiny(layout=layout, use_noisy_mel=use_noisy_mel).eval()
    npu = copy.deepcopy(cpu).to('npu')
    data = batch()
    nd = {k: v.to('npu') for k, v in data.items()}
    ce_cpu, _, context_cpu = cpu.ntp(data['condition'], data['condition_mask'], data['codes'], data['code_lengths'])
    ce_npu, _, context_npu = npu.ntp(nd['condition'], nd['condition_mask'], nd['codes'], nd['code_lengths'])
    torch.testing.assert_close(ce_npu.cpu(), ce_cpu, atol=3e-4, rtol=3e-4)
    time = torch.tensor([.3, .7])
    out_cpu = cpu.velocity(data['clean_mel'], data['noisy_mel'], time, context_cpu, valid_mask(data['mel_lengths'], 7))
    out_npu = npu.velocity(nd['clean_mel'], nd['noisy_mel'], time.to('npu'), context_npu, valid_mask(nd['mel_lengths'], 7))
    torch.testing.assert_close(out_npu.cpu(), out_cpu, atol=6e-4, rtol=6e-4)
    out_npu.square().mean().backward(retain_graph=True)
    out_cpu.square().mean().backward()
    sg = npu.semantic.layers[0].self_attn.k_proj.weight.grad
    assert sg.device.type == 'npu' and sg.isfinite().all() and sg.abs().sum() > 0
    torch.testing.assert_close(sg.cpu(), cpu.semantic.layers[0].self_attn.k_proj.weight.grad,
                               atol=6e-5, rtol=1e-3)
    assert npu.s3_head.weight.grad is None
    assert npu.mel_in.weight.grad.device.type == 'npu'
    ce_npu.backward()
    assert npu.s3_head.weight.grad.device.type == 'npu'
    assert npu.s3_head.weight.grad.isfinite().all()


@pytest.mark.parametrize('mode', [0, 1, 2])
def test_bf16_fm_only_updates_semantic_adapters_on_npu(mode):
    model = tiny('lora', checkpointing=True).to('npu')
    model.s3_head.weight.data.zero_()
    data = {k: v.to('npu') for k, v in batch().items()}
    data['condition'].requires_grad_()
    with torch.autocast('npu', dtype=torch.bfloat16):
        loss, _ = model(data, forced_modes=torch.full((2,), mode, device='npu'), ntp_weight=0)
    loss.backward()
    for gradient in (model.semantic.layers[0].self_attn.k_proj.lora_b.grad,
                     model.acoustic.layers[0].self_attn.k_proj.weight.grad, data['condition'].grad):
        assert gradient.device.type == 'npu'
        assert gradient.isfinite().all() and gradient.abs().sum() > 0
    assert model.s3_head.weight.grad.eq(0).all()
