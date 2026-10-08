"""Optional CUDA kernels; eager SDPA remains available for exact replay/debugging.

Packing removes only masked positions. Causal order and RoPE positions are
defined by the model before packing, including token-only CFG dropout.
"""
from dataclasses import dataclass
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def flash_functions():
    try:
        from flash_attn import flash_attn_varlen_func
        from flash_attn.bert_padding import index_first_axis, pad_input
    except ImportError as exc:
        raise RuntimeError('FlashAttention was requested; install the compatible '
                           'flash-attn wheel or set model.attention_backend=sdpa') from exc
    return flash_attn_varlen_func, index_first_axis, pad_input


@dataclass
class PackedAttention:
    query_indices: torch.Tensor
    key_indices: torch.Tensor
    cu_query: torch.Tensor
    cu_key: torch.Tensor
    max_query: int
    max_key: int
    batch: int
    query_width: int
    causal: bool

    @classmethod
    def from_masks(cls, queries, keys, *, causal=False):
        # Construct once per branch, reuse across all layers and recomputation.
        # Valid semantic positions may have internal holes (Whisper padding).
        # Compact BOTH Q and K in the same order for causal self-attention.
        if causal and queries is not keys:
            raise ValueError('Packed causal self-attention requires the same Q/K mask')
        def pack(mask):
            lengths = mask.sum(-1, dtype=torch.int32)
            cu = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
            return mask.flatten().nonzero().flatten(), cu, int(lengths.max())
        qi, cq, mq = pack(queries)
        ki, ck, mk = (qi, cq, mq) if queries is keys else pack(keys)
        if mq == 0 or mk == 0:
            raise ValueError('Attention needs at least one valid query and key')
        return cls(qi, ki, cq, ck, mq, mk, queries.shape[0], queries.shape[1], causal)

    def __call__(self, q, k, v):
        flash, gather, pad = flash_functions()
        def packed(x, indices):
            x = x.transpose(1, 2)
            return gather(x.reshape(-1, *x.shape[2:]), indices)
        output = flash(packed(q, self.query_indices), packed(k, self.key_indices),
                       packed(v, self.key_indices), self.cu_query, self.cu_key,
                       self.max_query, self.max_key, dropout_p=0., causal=self.causal)
        return pad(output, self.query_indices, self.batch, self.query_width).transpose(1, 2)


def eager_rms_norm(x, weight, eps):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight.to(x.dtype)


def eager_rotary(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


# Import only on the optional CUDA path; CPU/debugging needs no Triton.
@lru_cache(maxsize=1)
def fused_functions():
    from .cuda_kernels import rms_norm, rotary
    return rms_norm, rotary


def fused_rms_norm(x, weight, eps):
    return fused_functions()[0](x, weight, eps)


def fused_rotary(x, cos, sin):
    if cos.requires_grad or sin.requires_grad:
        return eager_rotary(x, cos, sin)
    return fused_functions()[1](x, cos, sin)
