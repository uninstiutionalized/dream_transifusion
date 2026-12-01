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
NPU_FUSED_ROPE = os.environ.get('TRANSFUSION_NPU_FUSED_ROPE', '1') != '0'
NPU_VARLEN_ATTENTION = os.environ.get('TRANSFUSION_VARLEN_ATTENTION', '1') != '0'
NPU_NATIVE_GQA = os.environ.get('TRANSFUSION_NATIVE_GQA', '1') != '0'
NPU_SEQUENCE_FIRST = os.environ.get('TRANSFUSION_SEQUENCE_FIRST', '1') != '0'
_CAUSAL_MASK_CACHE = {}


def _cached_causal_mask(device, size=2048):
    key = (str(device), size)
    mask = _CAUSAL_MASK_CACHE.get(key)
    if mask is None:
        mask = torch.ones(size, size, device=device, dtype=torch.bool).triu(1)
        _CAUSAL_MASK_CACHE[key] = mask
    return mask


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
        self.fast = False

    def forward(self, x):
        if x.device.type == 'npu' and NPU_FUSED_OPS:
            import torch_npu
            if self.fast:
                shape = x.shape
                return torch_npu.npu_rms_norm(x.reshape(-1, shape[-1]),
                    self.weight.to(x.dtype), epsilon=self.eps)[0].view(shape)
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
            # A permanently merged adapter is also valid for a fully frozen
            # branch during the training loop.  Keep the stricter guard for
            # trainable adapters: merging those would silently cut their
            # gradient path.
            trainable = (self.base.weight.requires_grad or
                         self.lora_a.requires_grad or self.lora_b.requires_grad)
            if trainable and (torch.is_grad_enabled() or self.training):
                raise RuntimeError('Merged trainable adapters are only valid for no-grad evaluation')
            return F.linear(x, self.merged_weight, self.base.bias)
        return self.base(x) + F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b) * self.scale


@contextmanager
def merged_lora_weights(branch, enabled=True):
    """Refresh temporary inference weights each generation; never change parameters."""
    modules = [m for m in branch.modules() if isinstance(m, LoRALinear)] if enabled else []
    previous = {module: module.merged_weight for module in modules}
    try:
        with torch.no_grad():
            for module in modules:
                with torch.autocast(device_type=module.base.weight.device.type, enabled=False):
                    weight = module.base.weight.float() + (module.lora_b.float() @ module.lora_a.float()) * module.scale
                module.merged_weight = weight.to(module.base.weight.dtype)
        yield
    finally:
        for module in modules:
            module.merged_weight = previous[module]


def merge_frozen_lora_weights(branch):
    """Keep frozen LoRA adapters as one linear weight for every forward.

    Acoustic-only Dream runs execute the semantic decoder once per optimizer
    update but never train it.  Recomputing ``base(x) + LoRA(x)`` at every
    layer pays for two extra GEMMs and dropout for no gradient benefit.  This
    helper is called once after the model has moved to its training device;
    the original base and adapter parameters remain in the state dict for
    checkpoint compatibility.
    """
    modules = [m for m in branch.modules() if isinstance(m, LoRALinear)]
    with torch.no_grad():
        for module in modules:
            if module.base.weight.requires_grad or module.lora_a.requires_grad or module.lora_b.requires_grad:
                raise ValueError('Only fully frozen LoRA modules can be permanently merged')
            with torch.autocast(device_type=module.base.weight.device.type, enabled=False):
                weight = module.base.weight.float() + (module.lora_b.float() @ module.lora_a.float()) * module.scale
            module.merged_weight = weight.to(module.base.weight.dtype)
    return len(modules)


def set_branch_mode(branch, mode, rank, alpha, dropout):
    # ``frozen`` still installs LoRA wrappers when a pretrained adapter
    # checkpoint is loaded, but all base and adapter tensors remain frozen.
    # This lets an acoustic-only ablation use exactly the same Dream/TIMUSE
    # weights and KV computation without silently training the semantic path.
    branch.requires_grad_(mode == 'full')
    if mode in ('lora', 'frozen'):
        for layer in branch.layers:
            for module in (layer.self_attn, layer.mlp):
                for name, child in list(module.named_children()):
                    if isinstance(child, nn.Linear):
                        setattr(module, name, LoRALinear(child, rank, alpha, dropout))
        if mode == 'frozen':
            branch.requires_grad_(False)
    elif mode != 'full':
        raise ValueError(f'Unknown branch mode {mode}')


def rotary_factors(positions, dim, theta, dtype, *, full_width=False):
    freq = theta ** (-torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim)
    angle = positions.float()[..., None] * freq
    cos, sin = angle.cos()[:, None].to(dtype), angle.sin()[:, None].to(dtype)
    if full_width:
        # Shared by every layer and both Q/K. Never concatenate per layer.
        cos, sin = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
    return cos, sin


def rotary(x, positions, theta, fast=False):
    # Qwen3 uses split-half rotation (not even/odd interleaving).
    cos, sin = positions if isinstance(positions, tuple) else rotary_factors(positions, x.shape[-1], theta, x.dtype)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    if x.device.type == 'npu' and NPU_FUSED_OPS and NPU_FUSED_ROPE:
        # CANN's rotary_mul consumes full-width factors and performs the
        # split-half rotation in one kernel.  The two halves use the same
        # factors: rotary_mul(x, cos, sin) computes
        # [a*cos-b*sin, b*cos+a*sin].
        import torch_npu
        if hasattr(torch_npu, 'npu_rotary_mul'):
            r1 = cos if cos.shape[-1] == x.shape[-1] else torch.cat((cos, cos), dim=-1)
            r2 = sin if sin.shape[-1] == x.shape[-1] else torch.cat((sin, sin), dim=-1)
            if fast and not r1.requires_grad and not r2.requires_grad:
                from .ascend_fast_ops import rotary as fast_rotary
                return fast_rotary(x, r1, r2)
            return torch_npu.npu_rotary_mul(x, r1, r2)
    a, b = x.chunk(2, dim=-1)
    cos, sin = cos[..., :a.shape[-1]], sin[..., :a.shape[-1]]
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def native_rotary(x, positions, theta):
    """NativeAudioDLM's even/odd rotary convention, without Q/K norms."""
    if isinstance(positions, tuple):
        raise ValueError('Native rotary requires raw position ids')
    dim = x.shape[-1]
    inv = theta ** (-torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim)
    angles = positions.float().unsqueeze(-1) * inv
    cos = angles.cos().unsqueeze(-2)
    sin = angles.sin().unsqueeze(-2)
    even, odd = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2).to(x.dtype)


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
    # CANN's fused attention accepts Q with 16 heads and K/V with 8 heads.
    # Keep the native GQA representation during both forward and backward;
    # the old path below remains the portable fallback for unsupported shapes.
    if (q.device.type == 'npu' and NPU_FUSED_OPS and NPU_NATIVE_GQA
            and q.dtype in (torch.bfloat16, torch.float16)
            and q.shape[1] % k.shape[1] == 0):
        import torch_npu
        if hasattr(torch_npu, 'npu_fusion_attention'):
            kwargs = dict(head_num=q.shape[1], input_layout='BNSD',
                          keep_prob=1.0, scale=q.shape[-1] ** -0.5)
            if causal:
                triangle = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool, device=q.device).tril()
                mask = triangle if mask is None else mask & triangle
            if mask is not None:
                if mask.ndim == 4 and mask.shape[-2] == 1 and q.shape[-2] != 1:
                    mask = mask.expand(*mask.shape[:-2], q.shape[-2], mask.shape[-1]).contiguous()
                kwargs['atten_mask'] = ~mask
            return torch_npu.npu_fusion_attention(q, k, v, **kwargs)[0]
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


@dataclass
class SequencePacking:
    """Reusable row-major gather/scatter indices; no host sync inside layers."""
    indices: torch.Tensor
    ends: tuple[int, ...]
    shape: tuple[int, int]
    fast: bool = False

    @classmethod
    def from_mask(cls, mask, fast=False):
        if mask.ndim != 2 or mask.dtype != torch.bool:
            raise ValueError('Packing mask must be boolean [batch, sequence]')
        ends = tuple(mask.sum(1, dtype=torch.int64).cumsum(0).cpu().tolist())
        # Only indices and small sequence metadata touch the host; activations
        # stay on the accelerator. Nonzero runs once, outside checkpointed layers.
        indices = mask.flatten().nonzero().flatten()
        return cls(indices, ends, tuple(mask.shape), fast)

    @property
    def full(self):
        return self.indices.numel() == self.shape[0] * self.shape[1]

    @property
    def lengths(self):
        return tuple(b-a for a, b in zip((0, *self.ends[:-1]), self.ends))

    def pack(self, x):
        """[B,S,...] -> [T,...], preserving the order across holes in masks."""
        flat = x.flatten(0, 1)
        if not self.full and self.fast:
            from .ascend_fast_ops import index_first_axis
            return index_first_axis(flat, self.indices)
        return flat if self.full else flat.index_select(0, self.indices)

    def unpack(self, x):
        if self.full:
            return x.view(*self.shape, *x.shape[1:])
        if self.fast:
            from .ascend_fast_ops import pad_first_axis
            return pad_first_axis(x, self.indices, self.shape[0] * self.shape[1]).view(
                *self.shape, *x.shape[1:])
        flat = x.new_zeros(self.shape[0] * self.shape[1], *x.shape[1:])
        return flat.index_copy(0, self.indices, x).view(*self.shape, *x.shape[1:])


@dataclass
class PackedAttentionPlan:
    query: SequencePacking
    key: SequencePacking
    causal: bool = False
    blocked: torch.Tensor | None = None

    @classmethod
    def from_masks(cls, query, key, causal=False, fast=False):
        qp = SequencePacking.from_mask(query, fast=fast)
        kp = qp if key is query else SequencePacking.from_mask(key, fast=fast)
        if any(n <= 0 for n in (*qp.lengths, *kp.lengths)):
            raise ValueError('Each attention segment needs a valid query and key')
        if causal and qp.lengths != kp.lengths:
            raise ValueError('Packed causal attention requires matching self-attention segments')
        # sparse_mode=2 is CANN left-aligned causal, with a shared compressed
        # 2048-square mask; actual per-row lengths enforce segment boundaries.
        blocked = (_cached_causal_mask(query.device)
                   if causal and query.device.type == 'npu' else None)
        return cls(qp, kp, causal, blocked)


def packed_attention(q, k, v, q_valid=None, k_valid=None, *, causal=False,
                     plan=None, sequence_first=False):
    """Attention over packed variable-length rows.

    Padding and row-specific CFG-dropped keys are removed before the NPU
    FlashAttention call.  TND segment endpoints keep rows independent; RoPE
    has already been applied with the original absolute positions, so packing
    does not change positional or causal semantics.
    """
    if plan is None:
        plan = PackedAttentionPlan.from_masks(q_valid, k_valid, causal)
    if not sequence_first:
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    q_flat, k_flat, v_flat = plan.query.pack(q), plan.key.pack(k), plan.key.pack(v)
    output = None
    if q.device.type == 'npu' and NPU_FUSED_OPS and q.dtype in (torch.bfloat16, torch.float16):
        import torch_npu
        if hasattr(torch_npu, 'npu_fusion_attention'):
            kwargs = dict(head_num=q.shape[2], input_layout='TND',
                          actual_seq_qlen=plan.query.ends, actual_seq_kvlen=plan.key.ends,
                          keep_prob=1.0, scale=q.shape[-1] ** -0.5)
            if plan.causal:
                kwargs.update(atten_mask=plan.blocked, sparse_mode=2)
            output = torch_npu.npu_fusion_attention(q_flat, k_flat, v_flat, **kwargs)[0]
    if output is None:
        # Reference/fallback implementation.  It has the same packed memory
        # contract and is useful for CPU parity tests and unsupported CANN ops.
        pieces, q_start, k_start = [], 0, 0
        for q_len, k_len in zip(plan.query.lengths, plan.key.lengths):
            q_piece = q_flat[q_start:q_start + q_len].transpose(0, 1).unsqueeze(0)
            k_piece = k_flat[k_start:k_start + k_len].transpose(0, 1).unsqueeze(0)
            v_piece = v_flat[k_start:k_start + k_len].transpose(0, 1).unsqueeze(0)
            if q_piece.shape[1] != k_piece.shape[1]:
                groups = q_piece.shape[1] // k_piece.shape[1]
                k_piece = k_piece.repeat_interleave(groups, dim=1)
                v_piece = v_piece.repeat_interleave(groups, dim=1)
            pieces.append(F.scaled_dot_product_attention(
                q_piece, k_piece, v_piece, is_causal=plan.causal, dropout_p=0.0
            ).squeeze(0).transpose(0, 1))
            q_start += q_len
            k_start += k_len
        output = torch.cat(pieces, dim=0) if pieces else q_flat.new_empty(q_flat.shape)
    output = plan.query.unpack(output)
    return output if sequence_first else output.transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, spec, native_style=False):
        super().__init__()
        self.spec = spec
        self.native_style = bool(native_style)
        self.fast = False
        self.q_proj = nn.Linear(spec.hidden_size, spec.num_attention_heads * spec.head_dim, bias=False)
        self.k_proj = nn.Linear(spec.hidden_size, spec.num_key_value_heads * spec.head_dim, bias=False)
        self.v_proj = nn.Linear(spec.hidden_size, spec.num_key_value_heads * spec.head_dim, bias=False)
        self.o_proj = nn.Linear(spec.num_attention_heads * spec.head_dim, spec.hidden_size, bias=False)
        self.q_norm = RMSNorm(spec.head_dim, spec.rms_norm_eps)
        self.k_norm = RMSNorm(spec.head_dim, spec.rms_norm_eps)
        if self.native_style:
            # NativeAudioDLM has no per-head Q/K normalization parameters.
            self.q_norm.requires_grad_(False)
            self.k_norm.requires_grad_(False)

    def project(self, x, positions, sequence_first=False):
        b, t = x.shape[:2]
        def shape(y, heads):
            y = y.view(b, t, heads, self.spec.head_dim)
            return y if sequence_first else y.transpose(1, 2)
        if sequence_first and not self.native_style:
            positions = tuple(p.transpose(1, 2) for p in positions)
        q = shape(self.q_proj(x), self.spec.num_attention_heads)
        k = shape(self.k_proj(x), self.spec.num_key_value_heads)
        v = shape(self.v_proj(x), self.spec.num_key_value_heads)
        if self.native_style:
            return native_rotary(q, positions, self.spec.rope_theta), native_rotary(k, positions, self.spec.rope_theta), v
        return self.q_norm(rotary(q, positions, self.spec.rope_theta, self.fast)), self.k_norm(rotary(k, positions, self.spec.rope_theta, self.fast)), v

    def output(self, x, sequence_first=False):
        return self.o_proj((x if sequence_first else x.transpose(1, 2)).flatten(2))


class MLP(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.gate_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.up_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.down_proj = nn.Linear(spec.intermediate_size, spec.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, spec, native_style=False):
        super().__init__()
        self.input_layernorm = RMSNorm(spec.hidden_size, spec.rms_norm_eps)
        self.self_attn = Attention(spec, native_style=native_style)
        self.post_attention_layernorm = RMSNorm(spec.hidden_size, spec.rms_norm_eps)
        self.mlp = MLP(spec)

    def forward(self, x, positions, mask, context=None, cache=None, layer_idx=0,
                attention_plan=None):
        # Normalize/rotate contiguous BSND projections. Returning to BNSD is
        # only a stride view, unlike normalizing a transposed input in CANN.
        sequence_first = (NPU_SEQUENCE_FIRST and x.device.type == 'npu'
                          and cache is None)
        q, k, v = self.self_attn.project(self.input_layernorm(x), positions, sequence_first)
        own_k, own_v = (k.transpose(1, 2), v.transpose(1, 2)) if sequence_first else (k, v)
        if cache is not None:
            k, v = cache.update(layer_idx, k, v)
        if context is not None:
            dim = 1 if sequence_first else 2
            ck, cv = (a.transpose(1, 2) for a in context) if sequence_first else context
            k, v = torch.cat((ck, k), dim=dim), torch.cat((cv, v), dim=dim)
        if attention_plan is not None:
            attn = packed_attention(q, k, v, plan=attention_plan, sequence_first=sequence_first)
        else:
            if sequence_first:
                q, k, v = (a.transpose(1, 2) for a in (q, k, v))
            attn = attention(q, k, v, mask)
            if sequence_first:
                attn = attn.transpose(1, 2)
        x = x + self.self_attn.output(attn, sequence_first)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, own_k, own_v


class Branch(nn.Module):
    def __init__(self, spec, native_style=False):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(spec, native_style=native_style) for _ in range(spec.num_hidden_layers)])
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
