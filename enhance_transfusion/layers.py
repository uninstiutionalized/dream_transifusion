"""Qwen3-compatible building blocks; no Transformers version or CUDA extension dependency.

Attention follows Qwen3's per-head Q/K normalization and explicit head_dim.
The AR/NAR split follows YuE2's Mixture-of-Transformers design (Apache-2.0).
"""
from __future__ import annotations

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

NPU_FUSED_OPS = os.environ.get('TRANSFUSION_NPU_FUSED', '1') != '0'


@dataclass
class QwenSpec:
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768


class RMSNorm(nn.Module):
    def __init__(self, size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        if x.device.type == 'npu' and NPU_FUSED_OPS:
            import torch_npu
            return torch_npu.npu_rms_norm(x, self.weight.to(x.dtype), epsilon=self.eps)[0]
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class LoRALinear(nn.Module):
    """A frozen base linear with explicitly owned, FP32 trainable adapters."""
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank
        self.merged_weight = None

    def forward(self, x):
        if self.merged_weight is not None:
            if torch.is_grad_enabled() or self.training:
                raise RuntimeError('Merged adapters are only valid for no-grad evaluation')
            return F.linear(x, self.merged_weight, self.base.bias)
        return self.base(x) + F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b) * self.scale


@contextmanager
def merged_lora_weights(branch, enabled=True):
    """Refresh temporary inference weights each generation; never change parameters."""
    modules = [m for m in branch.modules() if isinstance(m, LoRALinear)] if enabled else []
    try:
        with torch.no_grad():
            for module in modules:
                with torch.autocast(device_type=module.base.weight.device.type, enabled=False):
                    weight = module.base.weight.float() + (module.lora_b.float() @ module.lora_a.float()) * module.scale
                module.merged_weight = weight.to(module.base.weight.dtype)
        yield
    finally:
        for module in modules:
            module.merged_weight = None


def set_branch_mode(branch, mode, rank, alpha, dropout):
    branch.requires_grad_(mode == 'full')
    if mode == 'lora':
        for layer in branch.layers:
            for module in (layer.self_attn, layer.mlp):
                for name, child in list(module.named_children()):
                    if isinstance(child, nn.Linear):
                        setattr(module, name, LoRALinear(child, rank, alpha, dropout))
    elif mode != 'full':
        raise ValueError(f'Unknown branch mode {mode}')


def rotary_factors(positions, dim, theta, dtype):
    freq = theta ** (-torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim)
    angle = positions.float()[..., None] * freq
    return angle.cos()[:, None].to(dtype), angle.sin()[:, None].to(dtype)


def rotary(x, positions, theta):
    # Qwen3 uses split-half rotation (not even/odd interleaving).
    cos, sin = positions if isinstance(positions, tuple) else rotary_factors(positions, x.shape[-1], theta, x.dtype)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def attention(q, k, v, mask=None, causal=False):
    if (q.device.type == 'npu' and NPU_FUSED_OPS and not torch.is_grad_enabled()
            and q.shape[-2] == 1 and q.shape[-1] == 128
            and q.dtype in (torch.bfloat16, torch.float16) and not causal):
        # CANN's incremental inference kernel supports GQA directly and avoids
        # materializing repeated full-history K/V for every generated token.
        import torch_npu
        return torch_npu.npu_fused_infer_attention_score(q, k, v,
            num_heads=q.shape[1], num_key_value_heads=k.shape[1],
            input_layout='BNSD', scale=q.shape[-1]**-.5,
            atten_mask=None if mask is None else ~mask)[0]
    # Explicit GQA expansion is portable on torch_npu 2.6, unlike enable_gqa.
    groups = q.shape[1] // k.shape[1]
    if groups != 1:
        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
    # CANN 8.2 FlashAttention accepts [B,1,Sq,Skv], but does not broadcast
    # the query axis of [B,1,1,Skv] when Sq > 1.
    if q.device.type == 'npu' and mask is not None and mask.shape[-2] == 1 and q.shape[-2] != 1:
        mask = mask.expand(*mask.shape[:-2], q.shape[-2], mask.shape[-1]).contiguous()
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                          is_causal=causal, dropout_p=0.0)


class Attention(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.q_proj = nn.Linear(spec.hidden_size, spec.num_attention_heads * spec.head_dim, bias=False)
        self.k_proj = nn.Linear(spec.hidden_size, spec.num_key_value_heads * spec.head_dim, bias=False)
        self.v_proj = nn.Linear(spec.hidden_size, spec.num_key_value_heads * spec.head_dim, bias=False)
        self.o_proj = nn.Linear(spec.num_attention_heads * spec.head_dim, spec.hidden_size, bias=False)
        self.q_norm = RMSNorm(spec.head_dim, spec.rms_norm_eps)
        self.k_norm = RMSNorm(spec.head_dim, spec.rms_norm_eps)

    def project(self, x, positions):
        b, t = x.shape[:2]
        def shape(y, heads):
            return y.view(b, t, heads, self.spec.head_dim).transpose(1, 2)
        q = self.q_norm(shape(self.q_proj(x), self.spec.num_attention_heads))
        k = self.k_norm(shape(self.k_proj(x), self.spec.num_key_value_heads))
        v = shape(self.v_proj(x), self.spec.num_key_value_heads)
        return rotary(q, positions, self.spec.rope_theta), rotary(k, positions, self.spec.rope_theta), v

    def output(self, x):
        return self.o_proj(x.transpose(1, 2).contiguous().flatten(2))


class MLP(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.gate_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.up_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.down_proj = nn.Linear(spec.intermediate_size, spec.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.input_layernorm = RMSNorm(spec.hidden_size, spec.rms_norm_eps)
        self.self_attn = Attention(spec)
        self.post_attention_layernorm = RMSNorm(spec.hidden_size, spec.rms_norm_eps)
        self.mlp = MLP(spec)

    def forward(self, x, positions, mask, context=None, cache=None, layer_idx=0):
        q, k, v = self.self_attn.project(self.input_layernorm(x), positions)
        own_k, own_v = k, v
        if cache is not None:
            k, v = cache.update(layer_idx, k, v)
        if context is not None:
            k = torch.cat((context[0], k), dim=2)
            v = torch.cat((context[1], v), dim=2)
        x = x + self.self_attn.output(attention(q, k, v, mask))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, own_k, own_v


class Branch(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(spec) for _ in range(spec.num_hidden_layers)])
        self.norm = RMSNorm(spec.hidden_size, spec.rms_norm_eps)


class StaticCache:
    """Append-only cache: no full-history torch.cat on each generated token."""
    def __init__(self, capacity):
        self.capacity, self.start, self.width = capacity, 0, 0
        self.keys, self.values = {}, {}

    def update(self, layer, k, v):
        if layer not in self.keys:
            shape = (*k.shape[:2], self.capacity, k.shape[-1])
            self.keys[layer], self.values[layer] = k.new_zeros(shape), v.new_zeros(shape)
        end = self.start + k.shape[2]
        if end > self.capacity:
            raise ValueError('AR cache capacity exceeded')
        self.keys[layer][:, :, self.start:end].copy_(k)
        self.values[layer][:, :, self.start:end].copy_(v)
        self.width = end
        return self.keys[layer][:, :, :end], self.values[layer][:, :, :end]

    def advance(self):
        self.start = self.width


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, t):
        freq = torch.exp(-math.log(10000) * torch.arange(128, device=t.device).float() / 128)
        angle = t.float()[:, None] * freq
        return self.mlp(torch.cat((angle.cos(), angle.sin()), dim=-1))
