"""CUDA forward/backward parity, causal holes, CFG isolation and checkpointing."""
import copy

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from enhance_transfusion.fast_ops import PackedAttention, eager_rms_norm, eager_rotary, fused_rms_norm, fused_rotary
from enhance_transfusion.layers import attention, rotary_factors
from test_transfusion import tiny, batch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('causal', [True, False])
def test_packed_flash_outputs_and_all_qkv_gradients(causal):
    pytest.importorskip('flash_attn')
    torch.manual_seed(131)
    b, tq, tk = 2, 19, 19 if causal else 31
    q = torch.randn(b, 4, tq, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(b, 2, tk, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    qm = torch.ones(b, tq, device='cuda', dtype=torch.bool)
    qm[0, 3:5] = False  # Internal Whisper padding, not just right padding.
    qm[0, -3:] = False
    km = qm if causal else torch.ones(b, tk, device='cuda', dtype=torch.bool)
    if not causal:
        km[0, 6:12] = False  # token-only CFG holes
        km[1, -4:] = False
    packed = PackedAttention.from_masks(qm, km, causal=causal)
    mask = km[:, None, None]
    if causal:
        mask = mask & (torch.arange(tq, device='cuda')[:, None] >= torch.arange(tk, device='cuda')[None])[None, None]
    cotangent = torch.randn_like(q) * qm[:, None, :, None]
    with sdpa_kernel(SDPBackend.MATH):
        expected = attention(q, k, v, mask)
    expected_grads = torch.autograd.grad(expected, (q, k, v), cotangent)
    actual = attention(q, k, v, packed)
    actual_grads = torch.autograd.grad(actual, (q, k, v), cotangent)
    torch.testing.assert_close(actual * qm[:, None, :, None], expected * qm[:, None, :, None], rtol=.025, atol=.015)
    for a, e in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, e, rtol=.04, atol=.025)
    assert actual.masked_select(~qm[:, None, :, None]).count_nonzero() == 0


@pytest.mark.parametrize('width', [128, 1024])
def test_fused_norm_and_rotary_forward_backward(width):
    torch.manual_seed(61)
    x = torch.randn(2, 17, 4, width, device='cuda', dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    w = torch.randn(width, device='cuda', requires_grad=True)
    cotangent = torch.randn_like(x)
    pos = torch.arange(17, device='cuda')[None].expand(2, -1)
    c, s = rotary_factors(pos, width, 1000000., x.dtype)
    outputs, gradients = [], []
    for norm, rope in [(eager_rms_norm, eager_rotary), (fused_rms_norm, fused_rotary)]:
        out = rope(norm(x, w, 1e-6), c, s)
        outputs.append(out)
        gradients.append(torch.autograd.grad(out, (x, w), cotangent))
    torch.testing.assert_close(outputs[0], outputs[1], rtol=.03, atol=.04)
    for a, e in zip(gradients[0], gradients[1]):
        # Fusing changes bf16 intermediate rounding; compare aggregate gradient
        # error as well as absolute elementwise error near zero.
        assert (a.float() - e.float()).norm() / e.float().norm() < .02


@pytest.mark.parametrize('modes', [[0, 2], [2, 2], [1, 2]])
def test_optimized_model_loss_and_all_parameter_gradients(modes):
    pytest.importorskip('flash_attn')
    baseline = tiny(checkpointing=True).cuda()
    optimized = copy.deepcopy(baseline)
    optimized.configure_kernels('flash', True)
    data = {k: v.cuda() for k, v in batch().items()}
    losses = []
    for model in (baseline, optimized):
        torch.manual_seed(139)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = model(data, forced_modes=torch.tensor(modes, device='cuda'))
        loss.backward()
        losses.append(loss.detach())
    torch.testing.assert_close(losses[0], losses[1], rtol=.015, atol=.01)
    for (name, a), (other, e) in zip(baseline.named_parameters(), optimized.named_parameters()):
        assert name == other
        assert a.grad is not None and e.grad is not None, name
        assert e.grad.isfinite().all(), name
        error = (a.grad.float() - e.grad.float()).norm()
        assert error <= .06 * a.grad.float().norm() + .003, (name, error.item())


def test_flash_cfg_and_causality_preserve_information_boundaries():
    pytest.importorskip('flash_attn')
    model = tiny().cuda().eval()
    model.configure_kernels('flash', True)
    data = {k: v.cuda() for k, v in batch().items()}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        _, _, ca = model.ntp(data['condition'], data['condition_mask'], data['codes'], data['code_lengths'])
        _, _, cb = model.ntp(data['condition'], data['condition_mask'], (data['codes'] + 2) % 8, data['code_lengths'])
        from enhance_transfusion.model import valid_mask
        mask = valid_mask(data['mel_lengths'], 7)
        def run(ctx, noisy):
            return model.velocity(data['clean_mel'], noisy, torch.tensor([.5, .5], device='cuda'),
                                  ctx, mask, torch.ones(2, device='cuda', dtype=torch.bool))
        torch.testing.assert_close(run(ca, data['noisy_mel']), run(cb, data['noisy_mel']), rtol=0, atol=0)
        assert not torch.allclose(run(ca, data['noisy_mel']), run(ca, data['noisy_mel'] + 1))
        prefix, pmask = model.pack_prefix(data['condition'], data['condition_mask'])
        x = torch.cat((prefix, model.s3_embedding(data['codes']).to(prefix.dtype)), dim=1)
        smask = torch.cat((pmask, valid_mask(data['code_lengths'], 4)), dim=1)
        before, _ = model.semantic_forward(x, smask)
        x[:, -2:] += 10
        x[0, 2] = 100
        after, _ = model.semantic_forward(x, smask)
        valid = smask[:, :-2]
        torch.testing.assert_close(before[:, :-2][valid], after[:, :-2][valid], rtol=0, atol=0)
