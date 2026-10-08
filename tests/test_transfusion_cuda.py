"""CUDA masked-attention backend and checkpointed mixed-precision gradients."""
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from enhance_transfusion.layers import attention
from test_transfusion import tiny, batch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def test_masked_gqa_uses_memory_efficient_cuda_and_matches_math():
    q = torch.randn(2, 4, 17, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 2, 33, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    mask = torch.ones(2, 1, 1, 33, device='cuda', dtype=torch.bool)
    mask[0, ..., 30:] = False
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        actual = attention(q, k, v, mask)
        grads = torch.autograd.grad(actual.float().square().mean(), (q, k, v))
    with sdpa_kernel(SDPBackend.MATH):
        expected = attention(q, k, v, mask)
    torch.testing.assert_close(actual, expected, rtol=.02, atol=.01)
    assert all(g.isfinite().all() for g in grads)


def test_cuda_bf16_joint_gradient_and_cached_generation():
    model = tiny(checkpointing=True).cuda()
    data = {k: v.cuda() for k, v in batch().items()}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss, _ = model(data, forced_modes=torch.tensor([0, 2], device='cuda'))
    loss.backward()
    assert loss.isfinite()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        codes, lengths, context, capped = model.generate(data['condition'], data['condition_mask'], data['token_caps'])
        mel = model.sample_mel(data['noisy_mel'], data['mel_lengths'], context, steps=2, cfg_strength=.5)
    assert mel.isfinite().all()
    assert (lengths <= data['token_caps']).all()
    assert context.kv[0][0].dtype == torch.bfloat16
