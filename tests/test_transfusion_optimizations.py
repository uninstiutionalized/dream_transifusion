"""Reference tests for the CANN attention/memory optimizations."""

import copy
import pytest
import torch
from torch.nn import functional as F

from enhance_transfusion.layers import packed_attention
from enhance_dream.device import npu_available


def _dense(q, k, v, q_valid, k_valid, causal=False):
    groups = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    mask = k_valid[:, None, None, :].expand(q.shape[0], 1, q.shape[2], k.shape[2])
    if causal:
        mask = mask & torch.ones(q.shape[2], k.shape[2], dtype=torch.bool).tril()[None, None]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def test_packed_attention_removes_padding_and_preserves_causal_outputs():
    torch.manual_seed(7)
    q = torch.randn(2, 4, 7, 8, requires_grad=True)
    k = torch.randn(2, 2, 7, 8, requires_grad=True)
    v = torch.randn(2, 2, 7, 8, requires_grad=True)
    valid = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    packed = packed_attention(q, k, v, valid, valid, causal=True)
    dense = _dense(q, k, v, valid, valid, causal=True)
    selected = valid[:, None, :, None].expand_as(packed)
    torch.testing.assert_close(packed[selected], dense[selected], rtol=1e-5, atol=1e-6)
    packed.square().sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None


def test_packed_attention_respects_row_specific_cfg_key_drops():
    torch.manual_seed(8)
    q = torch.randn(2, 4, 5, 8)
    k = torch.randn(2, 2, 8, 8)
    v = torch.randn(2, 2, 8, 8)
    q_valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    k_valid = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    packed = packed_attention(q, k, v, q_valid, k_valid)
    dense = _dense(q, k, v, q_valid, k_valid)
    selected = q_valid[:, None, :, None].expand_as(packed)
    torch.testing.assert_close(packed[selected], dense[selected], rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not npu_available(), reason='Allocated Ascend runtime required')
@pytest.mark.parametrize('causal,length', [(True, 37), (False, 37), (True, 2305)])
@pytest.mark.parametrize('fast', [False, True])
def test_npu_packed_output_and_gradients_match_dense(causal, length, fast):
    from enhance_transfusion.layers import PackedAttentionPlan
    torch.manual_seed(222)
    device = 'npu'
    qlen, klen = length, length if causal else length + 11
    tensors = [torch.randn(2, h, s, 128, device=device, dtype=torch.bfloat16).requires_grad_()
               for h, s in ((4, qlen), (2, klen), (2, klen))]
    qmask = torch.ones(2, qlen, dtype=torch.bool, device=device)
    qmask[0, 2:5] = False
    qmask[0, -7:] = False
    kmask = qmask if causal else torch.ones(2, klen, dtype=torch.bool, device=device)
    if not causal:
        kmask[0, 5:19] = False  # CFG-style middle holes; row 1 retains everything.
        kmask[1, -5:] = False
    plan = PackedAttentionPlan.from_masks(qmask, kmask, causal, fast=fast)
    upstream = torch.randn_like(tensors[0]) * qmask[:, None, :, None]
    allow = kmask[:, None, None].expand(2, 1, qlen, klen).contiguous()
    if causal:
        allow &= torch.ones(qlen, klen, dtype=torch.bool, device=device).tril()
    dense = F.scaled_dot_product_attention(tensors[0], tensors[1].repeat_interleave(2, 1),
                                           tensors[2].repeat_interleave(2, 1), attn_mask=allow)
    reference = torch.autograd.grad(dense, tensors, upstream)
    packed = packed_attention(*tensors, plan=plan)
    gradients = torch.autograd.grad(packed, tensors, upstream)
    selected = qmask[:, None, :, None].expand_as(packed)
    torch.testing.assert_close(packed[selected].float(), dense[selected].float(), atol=.016, rtol=.015)
    # Native GQA and explicitly duplicated heads use different BF16 reduction
    # trees. Compare whole-vector relative error, not only near-zero elements.
    for actual, expected in zip(gradients, reference):
        assert actual.isfinite().all()
        assert float((actual.float()-expected.float()).norm()/expected.float().norm()) < .012
    assert gradients[0].transpose(1, 2)[~qmask].eq(0).all()
    assert gradients[1].transpose(1, 2)[~kmask].eq(0).all()
    assert gradients[2].transpose(1, 2)[~kmask].eq(0).all()


@pytest.mark.skipif(not npu_available(), reason='Allocated Ascend runtime required')
def test_fused_norm_and_rope_match_independent_formula():
    from enhance_transfusion.layers import RMSNorm, rotary, rotary_factors
    torch.manual_seed(91)
    x = torch.randn(2, 31, 4, 128, device='npu', dtype=torch.bfloat16).requires_grad_()
    norm = RMSNorm(128).to('npu')
    positions = torch.arange(31, device='npu')[None].expand(2, -1) + torch.tensor([3, 17], device='npu')[:, None]
    half = tuple(p.transpose(1, 2) for p in rotary_factors(positions, 128, 1e6, x.dtype))
    full = tuple(torch.cat((p, p), -1) for p in half)
    actual = rotary(norm(x), full, 1e6)
    normalized = (x.float()*torch.rsqrt(x.float().square().mean(-1, keepdim=True)+1e-6)).to(x.dtype)
    normalized = normalized*norm.weight.to(x.dtype)
    a, b = normalized.chunk(2, -1)
    c, s = half
    expected = torch.cat((a*c-b*s, b*c+a*s), -1)
    upstream = torch.randn_like(x)
    ag = torch.autograd.grad(actual, (x, norm.weight), upstream)
    eg = torch.autograd.grad(expected, (x, norm.weight), upstream)
    assert float((actual.float()-expected.float()).norm()/expected.float().norm()) < .009
    for a, e in zip(ag, eg):
        assert float((a.float()-e.float()).norm()/e.float().norm()) < .015


@pytest.mark.skipif(not npu_available(), reason='Allocated Ascend runtime required')
@pytest.mark.parametrize('use_noisy,drop,checkpointing', [(True, False, False), (True, True, True), (False, True, True)])
@pytest.mark.parametrize('fast', [False, True])
def test_packed_model_preserves_ntp_fm_and_semantic_gradients(use_noisy, drop, checkpointing, fast):
    from enhance_transfusion.layers import QwenSpec
    from enhance_transfusion.model import Transfusion, valid_mask
    torch.manual_seed(818)
    spec = QwenSpec(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=128)
    dense = Transfusion(spec, codebook_size=8, mel_dim=4, noisy_mel_layout='prefix',
                        use_noisy_mel=use_noisy, gradient_checkpointing=checkpointing,
                        varlen_attention=False).to('npu')
    packed = copy.deepcopy(dense)
    packed.varlen_attention = True
    packed.configure_fast_path(fast)
    condition = torch.randn(2, 5, 32, device='npu')
    cmask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]], device='npu', dtype=torch.bool)
    codes = torch.randint(0, 8, (2, 4), device='npu')
    lengths = torch.tensor([2, 4], device='npu')
    state, noisy = [torch.randn(2, 9, 4, device='npu') for _ in range(2)]
    mask = valid_mask(torch.tensor([5, 9], device='npu'), 9)
    outputs, grads = [], []
    for model in (dense, packed):
        with torch.autocast('npu', dtype=torch.bfloat16):
            ce, _, ctx = model.ntp(condition, cmask, codes, lengths)
            velocity = model.velocity(state, noisy, torch.tensor([.2, .7], device='npu'), ctx, mask,
                                      torch.tensor([drop, False], device='npu'))
            fm = velocity.float()[mask].square().mean()
        fm.backward(retain_graph=True)
        semantic_grad = model.semantic.layers[0].self_attn.k_proj.weight.grad.clone()
        assert semantic_grad.norm() > 0
        (ce+fm).backward()
        outputs.append((ce.detach(), velocity.detach()[mask]))
        grads.append(semantic_grad)
    for a, b in zip(*outputs):
        torch.testing.assert_close(a.float(), b.float(), atol=.02, rtol=.04)
    assert float((grads[0]-grads[1]).norm()/grads[0].norm()) < .04
