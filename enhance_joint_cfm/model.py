"""Trainable AR/NAR Mixture-of-Transformers with joint semantic/acoustic gradients."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from enhance_dream.diffusion_mask import sample_mask_ratio, sample_token_mask

from .layers import (Branch, StaticCache, TimestepEmbedding, set_branch_mode,
                     rotary_factors, merged_lora_weights, NPU_FUSED_OPS,
                     NPU_FUSED_ROPE, NPU_VARLEN_ATTENTION,
                     PackedAttentionPlan, RMSNorm, Attention, attention,
                     merge_frozen_lora_weights)


@dataclass
class SemanticContext:
    kv: list[tuple[torch.Tensor, torch.Tensor]]
    mask: torch.Tensor
    prefix_mask: torch.Tensor

    def detached(self):
        return SemanticContext([(k.detach(), v.detach()) for k, v in self.kv], self.mask, self.prefix_mask)

    def select(self, indices):
        return SemanticContext([(k[indices], v[indices]) for k, v in self.kv],
                               self.mask[indices], self.prefix_mask[indices])


@contextmanager
def evaluating(module):
    states = {child: child.training for child in module.modules()}
    module.eval()
    try:
        yield
    finally:
        for child, state in states.items():
            child.training = state


def valid_mask(lengths, width):
    return torch.arange(width, device=lengths.device)[None] < lengths[:, None]


def positions_from_mask(mask):
    return (mask.long().cumsum(-1) - 1).clamp_min(0)


def sample_modes(batch, p_pred, p_drop, device, generator=None):
    if not (0 <= p_pred <= 1 and 0 <= p_drop <= 1 and p_pred + p_drop <= 1):
        raise ValueError('Invalid condition probabilities')
    draw = torch.rand(batch, device=device, generator=generator)
    # 0 = GT, 1 = generated, 2 = semantic token dropout.
    return torch.where(draw < p_drop, 2, torch.where(draw < p_drop + p_pred, 1, 0))


def replace_context_rows(original, selected, replacement):
    width = max(original.mask.shape[1], replacement.mask.shape[1])
    def mask_pad(x):
        return F.pad(x, (0, width - x.shape[-1]))
    kv = []
    for (k, v), (rk, rv) in zip(original.kv, replacement.kv):
        # Preserve the CE graph and route gradients only to the selected source.
        def replace(a, b):
            a = F.pad(a, (0, 0, 0, width - a.shape[2]))
            b = F.pad(b, (0, 0, 0, width - b.shape[2]))
            return a.index_copy(0, selected, b)
        kv.append((replace(k, rk), replace(v, rv)))
    return SemanticContext(kv, mask_pad(original.mask).index_copy(0, selected, mask_pad(replacement.mask)),
                           mask_pad(original.prefix_mask).index_copy(0, selected, mask_pad(replacement.prefix_mask)))


class DreamSemanticBranch(nn.Module):
    """Dream-v0 decoder with native per-layer KV extraction.

    ``transformers``' DreamModel intentionally hides its cache because Dream
    normally performs masked diffusion rather than autoregressive decoding.
    Transfusion needs the native K/V before GQA expansion, so this adapter runs
    the loaded decoder layers explicitly.  The layer weights remain the original
    Dream weights; only the surrounding call is different.  In particular,
    semantic K/V stay in the autograd graph and can receive FM gradients.
    """

    def __init__(self, path, *, torch_dtype=None, load_weights=True):
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as exc:  # pragma: no cover - exercised in runtime image
            raise RuntimeError('Dream semantic architecture requires transformers') from exc
        kwargs = {'trust_remote_code': True}
        if torch_dtype is not None:
            kwargs['torch_dtype'] = torch_dtype
        if load_weights:
            loaded = AutoModel.from_pretrained(str(path), **kwargs)
        else:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(str(path), trust_remote_code=True)
            loaded = AutoModel.from_config(config, trust_remote_code=True)
        decoder = getattr(loaded, 'model', None)
        if decoder is None or not hasattr(decoder, 'layers'):
            raise ValueError(f'Expected DreamModel.model.layers in {path}')
        # Keep only the decoder.  Dream's text lm_head is not used because S3
        # has an independent 4096-way head in Transfusion.
        self.decoder = decoder
        self.config = loaded.config
        del loaded

    @property
    def layers(self):
        return self.decoder.layers

    @property
    def norm(self):
        return self.decoder.norm

    @staticmethod
    def _rotate_half(x):
        left, right = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-right, left), dim=-1)

    @classmethod
    def _apply_rope(cls, q, k, cos, sin):
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        return q * cos + cls._rotate_half(q) * sin, k * cos + cls._rotate_half(k) * sin

    def _layer(self, x, layer, positions, mask, cache=None, layer_idx=0):
        residual = x
        hidden = layer.input_layernorm(x)
        attn = layer.self_attn
        batch, width, _ = hidden.shape
        q = attn.q_proj(hidden).view(batch, width, attn.num_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(hidden).view(batch, width, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(hidden).view(batch, width, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        # Dream's rotary embedding uses the same split-half convention as the
        # local Qwen-compatible layers, but its scaling is owned by the loaded
        # Dream module.  Reuse it so rope_theta/scaling remain exact.
        cos, sin = attn.rotary_emb(v, positions)
        q, k = self._apply_rope(q, k, cos, sin)
        own_k, own_v = k, v
        if cache is not None:
            k, v = cache.update(layer_idx, k, v)
        attn_out = attention(q, k, v, mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, width, attn.hidden_size)
        x = residual + attn.o_proj(attn_out)
        residual = x
        x = residual + layer.mlp(layer.post_attention_layernorm(x))
        return x, own_k, own_v

    def forward(self, x, mask, positions, *, cache=None, gradient_checkpointing=False):
        kv = []
        for index, layer in enumerate(self.layers):
            if gradient_checkpointing and self.training and torch.is_grad_enabled() and cache is None:
                def layer_fn(hidden, pos, attn_mask, block=layer, layer_index=index):
                    return self._layer(hidden, block, pos, attn_mask, layer_idx=layer_index)
                x, key, value = checkpoint(layer_fn, x, positions, mask, use_reentrant=False)
            else:
                x, key, value = self._layer(x, layer, positions, mask, cache=cache, layer_idx=index)
            kv.append((key, value))
        if cache is not None:
            cache.advance()
        return self.norm(x), kv


def load_timuse_lora(branch, path, *, trainable=True):
    """Import Dream PEFT adapters from the historical TIMUSE checkpoint.

    The original Dream trainer stores only trainable tensors under
    ``model_trainable``.  Its PEFT names are rooted at
    ``model.base_model.model.model.layers`` and use ``lora_A/B``.  The native
    Transfusion adapter wraps the same Dream decoder linears in
    :class:`LoRALinear`, whose names are rooted at ``decoder.layers`` and use
    ``lora_a/b``.  Copy exactly those adapter tensors and leave the base
    Dream weights, condition encoder, and audio heads untouched.
    """
    from .layers import LoRALinear

    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'TIMUSE LoRA checkpoint does not exist: {path}')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f'Unsupported TIMUSE LoRA payload: {path}')
    source = payload.get('model_trainable')
    if source is None:
        source = payload.get('state_dict')
    if source is None:
        # Also accept a directly exported trainable-state mapping.
        source = payload
    if not isinstance(source, dict):
        raise ValueError(f'TIMUSE LoRA trainable state is not a mapping: {path}')

    modules = dict(branch.named_modules())
    expected = {}
    for name, module in modules.items():
        if isinstance(module, LoRALinear):
            expected[f'{name}.lora_a'] = module.lora_a
            expected[f'{name}.lora_b'] = module.lora_b
    if not expected:
        raise ValueError('TIMUSE LoRA loading requires semantic LoRALinear modules')

    # PEFT has emitted all of the following roots over the lifetime of the
    # Dream trainer; accepting them makes the converter usable for exported
    # adapter-only state dicts as well as full training checkpoints.
    roots = (
        'model.base_model.model.model.layers.',
        'base_model.model.model.layers.',
        'model.model.layers.',
        'model.layers.',
    )
    loaded = {}
    ignored = 0
    for raw_key, value in source.items():
        if not isinstance(raw_key, str) or not isinstance(value, torch.Tensor):
            ignored += 1
            continue
        key = raw_key[7:] if raw_key.startswith('module.') else raw_key
        root = next((item for item in roots if key.startswith(item)), None)
        if root is None:
            ignored += 1
            continue
        suffix = key[len(root):]
        match = re.fullmatch(
            r'(\d+)\.(self_attn|mlp)\.([A-Za-z0-9_]+)\.lora_([AB])(?:\.default)?\.weight',
            suffix,
        )
        if match is None:
            ignored += 1
            continue
        layer, block, projection, letter = match.groups()
        suffix = f'{int(layer)}.{block}.{projection}.lora_'
        suffix += 'a' if letter == 'A' else 'b'
        # DreamSemanticBranch registers the decoder under ``decoder``.  The
        # fallback keeps adapter-only exports usable with a light test branch
        # (or a future branch that registers its layer list directly).
        destination = next((f'{root}layers.{suffix}' for root in ('decoder.', '',)
                            if f'{root}layers.{suffix}' in expected), None)
        if destination is None:
            destination = f'decoder.layers.{suffix}'
        if destination not in expected:
            raise ValueError(f'TIMUSE LoRA tensor has no Transfusion target: {raw_key}')
        if destination in loaded:
            raise ValueError(f'Duplicate TIMUSE LoRA tensor for {destination}')
        loaded[destination] = value

    missing = sorted(set(expected) - set(loaded))
    if missing:
        raise ValueError(
            f'TIMUSE LoRA checkpoint is incomplete: missing {len(missing)} adapters; '
            f'first missing={missing[:4]}'
        )
    with torch.no_grad():
        for name, value in loaded.items():
            parameter = expected[name]
            if tuple(value.shape) != tuple(parameter.shape):
                raise ValueError(
                    f'TIMUSE LoRA shape mismatch for {name}: '
                    f'{tuple(value.shape)} != {tuple(parameter.shape)}'
                )
            parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
            parameter.requires_grad_(trainable)
    del payload, source
    return {
        'checkpoint': str(path),
        'adapters': len(loaded) // 2,
        'tensors': len(loaded),
        'ignored_tensors': ignored,
    }


class Transfusion(nn.Module):
    def __init__(self, spec, *, semantic_spec=None, semantic_architecture='qwen',
                 semantic_branch=None, codebook_size=4096, mel_dim=100, use_noisy_mel=True,
                 noisy_mel_layout='concat', semantic_fm_grad=True,
                 semantic_fm_conditioning='gt_clean',
                 gradient_checkpointing=False, varlen_attention=True,
                 semantic_gradient_checkpointing=None,
                 acoustic_gradient_checkpointing=None,
                 condition_encoder=None, a800_fast_path=False,
                 dream_skip_full_mask=False,
                 semantic_mask_ratio_min=0.15, semantic_mask_ratio_max=0.95,
                 semantic_mask_ratio_schedule='cosine', semantic_mask_pattern='mixed',
                 semantic_span_mask_min=5, semantic_span_mask_max=50):
        super().__init__()
        self.spec, self.acoustic_spec = spec, spec
        self.semantic_spec = semantic_spec or spec
        if semantic_architecture not in ('qwen', 'dream7b', 'native'):
            raise ValueError(f'Unknown semantic architecture: {semantic_architecture}')
        self.semantic_architecture = semantic_architecture
        self.semantic_mode = 'lora'
        self.acoustic_mode = 'full'
        self._semantic_frozen = False
        self.codebook_size, self.mel_dim = codebook_size, mel_dim
        if (self.semantic_spec.num_hidden_layers != self.acoustic_spec.num_hidden_layers or
                self.semantic_spec.num_key_value_heads != self.acoustic_spec.num_key_value_heads or
                self.semantic_spec.head_dim != self.acoustic_spec.head_dim):
            raise ValueError(
                'Semantic/acoustic native KV must be layer-aligned with identical KV head count and head_dim'
            )
        self.use_noisy_mel = use_noisy_mel
        if noisy_mel_layout not in ('concat', 'prefix'):
            raise ValueError('noisy_mel_layout must be concat or prefix')
        self.noisy_mel_layout = noisy_mel_layout
        self.semantic_fm_grad = semantic_fm_grad
        if semantic_fm_conditioning not in ('gt_clean', 'dlm_latent', 'predicted_token_kv'):
            raise ValueError(
                'semantic_fm_conditioning must be gt_clean, dlm_latent or predicted_token_kv'
            )
        if semantic_architecture == 'qwen' and semantic_fm_conditioning != 'gt_clean':
            raise ValueError('DLM semantic FM conditioning requires a masked semantic branch')
        self.semantic_fm_conditioning = semantic_fm_conditioning
        self.semantic_mask_ratio_min = float(semantic_mask_ratio_min)
        self.semantic_mask_ratio_max = float(semantic_mask_ratio_max)
        self.semantic_mask_ratio_schedule = semantic_mask_ratio_schedule
        self.semantic_mask_pattern = semantic_mask_pattern
        self.semantic_span_mask_min = int(semantic_span_mask_min)
        self.semantic_span_mask_max = int(semantic_span_mask_max)
        if not 0.0 <= self.semantic_mask_ratio_min <= self.semantic_mask_ratio_max <= 1.0:
            raise ValueError('Invalid semantic DLM mask ratio range')
        if self.semantic_mask_ratio_schedule not in ('uniform', 'cosine'):
            raise ValueError('Unknown semantic DLM mask ratio schedule')
        if self.semantic_mask_pattern not in ('random', 'span', 'mixed'):
            raise ValueError('Unknown semantic DLM mask pattern')
        if self.semantic_span_mask_min < 1 or self.semantic_span_mask_max < self.semantic_span_mask_min:
            raise ValueError('Invalid semantic DLM span mask range')
        self.gradient_checkpointing = gradient_checkpointing
        self.semantic_gradient_checkpointing = (
            gradient_checkpointing if semantic_gradient_checkpointing is None
            else bool(semantic_gradient_checkpointing)
        )
        self.acoustic_gradient_checkpointing = (
            gradient_checkpointing if acoustic_gradient_checkpointing is None
            else bool(acoustic_gradient_checkpointing)
        )
        self.varlen_attention = varlen_attention
        self.dream_skip_full_mask = bool(dream_skip_full_mask)
        self.semantic = (semantic_branch if semantic_branch is not None else
                         Branch(self.semantic_spec, native_style=semantic_architecture == 'native'))
        self.acoustic = Branch(self.acoustic_spec)
        # The last input embedding is BOS; the last output class is EOS.
        # They are distinct parameters and EOS is never fed back as a speech code.
        self.s3_embedding = nn.Embedding(codebook_size + 1, self.semantic_spec.hidden_size)
        # Dream's original text mask embedding is not usable for the separate
        # 4096-way S3 vocabulary.  This parameter is its S3-domain equivalent.
        # Do not add it to historical Qwen models: keeping the parameter absent
        # there preserves their checkpoint key set and resume compatibility.
        if semantic_architecture in ('dream7b', 'native'):
            self.s3_mask_embedding = nn.Parameter(torch.empty(self.semantic_spec.hidden_size))
            nn.init.normal_(self.s3_mask_embedding, mean=0.0, std=0.02)
        else:
            self.register_parameter('s3_mask_embedding', None)
        self.s3_head = nn.Linear(self.semantic_spec.hidden_size, codebook_size + 1, bias=False)
        # Keep feature concatenation available for existing checkpoints. Prefix
        # conditioning shares the 100-D projection with the flow segment.
        feature_concat = use_noisy_mel and noisy_mel_layout == 'concat'
        self.mel_in = nn.Linear(mel_dim * (2 if feature_concat else 1), self.acoustic_spec.hidden_size)
        self.mel_out = nn.Linear(self.acoustic_spec.hidden_size, mel_dim)
        self.time_embedding = TimestepEmbedding(self.acoustic_spec.hidden_size)
        self.condition_encoder = condition_encoder
        self.initialization = {}
        self.configure_fast_path(a800_fast_path)

    def configure_fast_path(self, enabled):
        self.a800_fast_path = bool(enabled)
        for module in self.modules():
            if isinstance(module, (RMSNorm, Attention)):
                module.fast = self.a800_fast_path

    def load_qwen(self, directory):
        if self.semantic_architecture != 'qwen':
            raise ValueError('load_qwen is only valid for semantic_architecture=qwen')
        from safetensors import safe_open
        path = Path(directory) / 'model.safetensors'
        expected = set(self.semantic.state_dict())
        loaded = set()
        acoustic_state = self.acoustic.state_dict()
        with safe_open(str(path), framework='pt', device='cpu') as source:
            source_keys = set(source.keys())
            for key, value in self.semantic.state_dict().items():
                source_key = 'model.' + key
                if source_key not in source_keys:
                    raise ValueError(f'Missing Qwen tensor: {source_key}')
                tensor = source.get_tensor(source_key)
                if tensor.shape != value.shape:
                    raise ValueError(f'Qwen shape mismatch: {source_key}: {tensor.shape} != {value.shape}')
                value.copy_(tensor)
                acoustic_state[key].copy_(tensor)
                loaded.add(key)
            unexpected = source_keys - {'model.' + key for key in expected} - {'model.embed_tokens.weight', 'lm_head.weight'}
            if unexpected:
                raise ValueError(f'Unmapped Qwen tensors: {sorted(unexpected)}')
        self.initialization = {'checkpoint': str(path), 'tensors_per_branch': len(loaded),
                               'excluded': ['model.embed_tokens.weight', 'lm_head.weight']}
        return self.initialization

    def configure_training(self, cfg):
        self.semantic_mode = cfg['semantic_mode']
        self.acoustic_mode = cfg['acoustic_mode']
        for name in ('semantic', 'acoustic'):
            set_branch_mode(getattr(self, name), cfg[name + '_mode'], cfg['lora_rank'],
                            cfg['lora_alpha'], cfg['lora_dropout'])
        # NativeAudioDLM attention does not use the legacy per-head Q/K norm
        # modules.  set_branch_mode() enables the whole branch, so restore
        # their non-trainable state after the generic mode switch.
        if self.semantic_architecture == 'native':
            for layer in self.semantic.layers:
                layer.self_attn.q_norm.requires_grad_(False)
                layer.self_attn.k_norm.requires_grad_(False)
        if cfg['semantic_mode'] == 'frozen':
            self._semantic_frozen = True
            # The semantic branch includes the Dream decoder, S3 embedding/
            # head, and the Whisper condition projection.  Freezing all of
            # them is required for an acoustic-only run: semantic K/V are
            # detached in ``velocity`` and cannot carry FM gradients back.
            for root in ('semantic', 's3_embedding', 's3_mask_embedding',
                         's3_head', 'condition_encoder'):
                module = getattr(self, root, None)
                if module is not None:
                    module.requires_grad_(False)

    def train(self, mode=True):
        """Keep a frozen semantic decoder in eval mode after global train()."""
        super().train(mode)
        if self._semantic_frozen:
            self.semantic.eval()
            if self.condition_encoder is not None:
                self.condition_encoder.eval()
        return self

    def enable_joint_from_frozen(self):
        """Unfreeze the existing adapters/heads without recreating any weights."""
        from .layers import LoRALinear
        if self.semantic_mode != 'frozen':
            raise ValueError('Joint warmstart requires a frozen semantic source')
        self.semantic_mode = 'lora'
        self.semantic_fm_grad = True
        self._semantic_frozen = False
        for module in self.semantic.modules():
            if isinstance(module, LoRALinear):
                # This cache is separate from base.weight. Clearing it cannot
                # double-apply the frozen adapter or alter the original base.
                module.merged_weight = None
                for parameter in (module.lora_a, module.lora_b):
                    parameter.data = parameter.data.float()
                    parameter.requires_grad_(True)
        for name in ('s3_embedding', 's3_mask_embedding', 's3_head', 'condition_encoder'):
            module = getattr(self, name, None)
            if module is not None:
                module.requires_grad_(True)
        if self.condition_encoder is not None:
            self.condition_encoder.whisper.requires_grad_(False)
        self.train()

    def named_branch_parameters(self):
        groups = {'semantic': [], 'acoustic': []}
        semantic_roots = {'semantic', 's3_embedding', 's3_mask_embedding', 's3_head', 'condition_encoder'}
        seen = set()
        for name, value in self.named_parameters():
            if value.requires_grad:
                if id(value) in seen:
                    raise ValueError(f'Duplicate trainable parameter: {name}')
                seen.add(id(value))
                branch = 'semantic' if name.split('.')[0] in semantic_roots else 'acoustic'
                groups[branch].append((name, value))
        return groups

    def encode_condition(self, batch):
        if 'condition' in batch:  # Small deterministic tests, not production audio.
            return batch['condition'], batch['condition_mask']
        return self.condition_encoder(batch['whisper_mel'], batch['whisper_lengths'])

    def pack_prefix(self, condition, condition_mask):
        bos = self.s3_embedding.weight[self.codebook_size][None, None].expand(condition.shape[0], 1, -1)
        return torch.cat((condition, bos.to(condition.dtype)), dim=1), F.pad(condition_mask, (0, 1), value=True)

    def semantic_forward(self, x, mask, positions=None, cache=None, *, causal=True):
        if positions is None:
            positions = positions_from_mask(mask)
        if self.semantic_architecture == 'dream7b':
            # Dream owns its rotary scaling; preserve the same absolute position
            # tensor used by the historical Transfusion path.
            if not causal and cache is not None:
                raise ValueError('Bidirectional semantic attention cannot use an incremental cache')
            if (not causal and self.dream_skip_full_mask and
                    x.device.type == 'npu' and bool(mask.all())):
                # The DLM path is bidirectional.  When every row is valid,
                # passing no mask lets CANN use the native unmasked BNSD
                # FlashAttention kernel and avoids materializing B1SS.
                attention_mask = None
            elif causal:
                causal_mask = torch.arange(x.shape[1], device=x.device)[:, None] >= torch.arange(
                    mask.shape[1], device=x.device)[None]
                attention_mask = causal_mask[None, None] & mask[:, None, None]
            else:
                # Optional non-causal semantic attention for controlled
                # experiments. Production Dream DLM uses the causal branch
                # above to match its existing next-position alignment.
                attention_mask = mask[:, None, None]
            if cache is not None:
                qpos = torch.arange(cache.start, cache.start + x.shape[1], device=x.device)
                causal_mask = qpos[:, None] >= torch.arange(mask.shape[1], device=x.device)[None]
                attention_mask = causal_mask[None, None] & mask[:, None, None]
            return self.semantic(x, attention_mask, positions, cache=cache,
                                 gradient_checkpointing=self.semantic_gradient_checkpointing)
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        packed = (self.varlen_attention and NPU_VARLEN_ATTENTION and NPU_FUSED_OPS
                  and cache is None and x.device.type == 'npu'
                  and dtype in (torch.bfloat16, torch.float16)
                  and (self.a800_fast_path or not bool(mask.all())))
        plan, attention_mask = None, None
        if packed:
            plan = PackedAttentionPlan.from_masks(mask, mask, causal=causal, fast=self.a800_fast_path)
        elif cache is None:
            if causal:
                causal_mask = torch.arange(x.shape[1], device=x.device)[:, None] >= torch.arange(x.shape[1], device=x.device)[None]
                attention_mask = causal_mask[None, None] & mask[:, None, None]
            else:
                attention_mask = mask[:, None, None]
        else:
            qpos = torch.arange(cache.start, cache.start + x.shape[1], device=x.device)
            causal = qpos[:, None] >= torch.arange(mask.shape[1], device=x.device)[None]
            attention_mask = causal[None, None] & mask[:, None, None]
        # Every layer and both Q/K share positions. Compute trig once per sequence.
        if self.semantic_architecture == 'native':
            # NativeAudioDLM uses raw position ids with even/odd RoPE and no
            # Q/K normalization; the attention module applies that convention.
            attn_positions = positions
        else:
            attn_positions = rotary_factors(positions, self.semantic_spec.head_dim, self.semantic_spec.rope_theta, dtype,
                full_width=x.device.type == 'npu' and NPU_FUSED_OPS and NPU_FUSED_ROPE)
        kv = []
        for i, layer in enumerate(self.semantic.layers):
            if (self.semantic_gradient_checkpointing and self.training and
                    torch.is_grad_enabled() and cache is None):
                x, k, v = checkpoint(layer, x, attn_positions, attention_mask,
                                     attention_plan=plan, use_reentrant=False)
            else:
                x, k, v = layer(x, attn_positions, attention_mask, cache=cache, layer_idx=i,
                                attention_plan=plan)
            kv.append((k, v))
        if cache is not None:
            cache.advance()
        return self.semantic.norm(x), kv

    def encode_semantics(self, condition, condition_mask, codes, lengths, *, causal=None):
        """Differentiable pass over observed or previously generated codes.

        Dream's native decoder is bidirectional (`is_causal=False`) during
        masked DLM training and decoding; its target logits still use the
        preceding-position alignment. Qwen's historical Transfusion path is
        causal. The optional argument keeps both paths explicit.
        """
        prefix, prefix_mask = self.pack_prefix(condition, condition_mask)
        code_mask = valid_mask(lengths, codes.shape[1])
        x = torch.cat((prefix, self.s3_embedding(codes.clamp(0, self.codebook_size - 1)).to(prefix.dtype)), dim=1)
        mask = torch.cat((prefix_mask, code_mask), dim=1)
        if causal is None:
            causal = self.semantic_architecture == 'qwen'
        hidden, kv = self.semantic_forward(x, mask, causal=causal)
        context = SemanticContext(kv, mask, F.pad(prefix_mask, (0, codes.shape[1])))
        return hidden, context

    def dlm(self, condition, condition_mask, codes, lengths, *, return_context=False,
            compute_loss=True):
        """Dream-style masked diffusion LM objective over clean S3 tokens.

        The corruption is local to this objective.  The returned context is
        the masked/denoising semantic latent and is used by the
        ``dlm_latent`` FM variant; the historical ``gt_clean`` variant can
        still request a separate clean pass.  As in the existing Dream DLM
        trainer, logits use the preceding-position alignment from
        DreamAudioEnhancer, and cross-entropy is evaluated only where a token
        was replaced by the mask embedding.
        """
        if self.semantic_architecture == 'qwen':
            raise ValueError('dlm is only defined for masked semantic architectures')
        prefix, prefix_mask = self.pack_prefix(condition, condition_mask)
        code_mask = valid_mask(lengths, codes.shape[1])
        ratio = sample_mask_ratio(
            min_ratio=self.semantic_mask_ratio_min,
            max_ratio=self.semantic_mask_ratio_max,
            schedule=self.semantic_mask_ratio_schedule,
        )
        target_mask = sample_token_mask(
            batch_size=codes.shape[0], length=codes.shape[1], mask_ratio=ratio,
            pattern=self.semantic_mask_pattern,
            span_min=self.semantic_span_mask_min,
            span_max=self.semantic_span_mask_max,
            device=codes.device, lengths=lengths,
        ) & code_mask
        # S3 rows are guaranteed non-empty by the frontend. Keep the defensive
        # first-token fill on device so the semantic-mask path does not force
        # an NPU-to-host scalar synchronization on every update.
        empty = ~target_mask.any(dim=1)
        first = torch.zeros_like(target_mask)
        first[:, 0] = True
        target_mask = target_mask | (empty[:, None] & first)
        token_embeds = self.s3_embedding(codes.clamp(0, self.codebook_size - 1)).to(prefix.dtype)
        mask_embed = self.s3_mask_embedding.to(prefix.dtype).view(1, 1, -1)
        token_embeds = torch.where(target_mask[..., None], mask_embed, token_embeds)
        x = torch.cat((prefix, token_embeds), dim=1)
        mask = torch.cat((prefix_mask, code_mask), dim=1)
        hidden, kv = self.semantic_forward(x, mask, causal=False)
        prefix_width = prefix.shape[1]
        if not compute_loss:
            # Acoustic-only runs still need the final DLM latent/KV, but the
            # semantic CE has no trainable consumer.  Avoid materializing the
            # 4096-way S3 logits and its cross entropy entirely.
            loss = hidden.new_zeros(())
            accuracy = hidden.new_zeros(())
            if return_context:
                context = SemanticContext(kv, mask, F.pad(prefix_mask, (0, codes.shape[1])))
                return loss, accuracy, target_mask.sum().detach(), context
            return loss, accuracy, target_mask.sum().detach()
        logits = self.s3_head(hidden)
        # DreamAudioEnhancer's DLM objective uses the Dream decoder's native
        # next-position alignment: position i-1 predicts target i.  Keep the
        # alignment even though only masked S3 positions contribute to CE.
        aligned_logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
        selected_logits = aligned_logits[:, prefix_width:prefix_width + codes.shape[1]][target_mask].float()
        selected_targets = codes[target_mask].long()
        loss = F.cross_entropy(selected_logits, selected_targets)
        with torch.no_grad():
            accuracy = selected_logits.argmax(-1).eq(selected_targets).float().mean()
        if return_context:
            context = SemanticContext(kv, mask, F.pad(prefix_mask, (0, codes.shape[1])))
            return loss, accuracy.detach(), target_mask.sum().detach(), context
        return loss, accuracy.detach(), target_mask.sum().detach()

    def ntp(self, condition, condition_mask, codes, lengths):
        hidden, context = self.encode_semantics(condition, condition_mask, codes, lengths)
        # BOS predicts z0, each code predicts its successor, last code predicts EOS.
        logits = self.s3_head(hidden[:, condition.shape[1]:])
        target = F.pad(codes, (0, 1), value=self.codebook_size)
        index = torch.arange(target.shape[1], device=target.device)[None]
        target = torch.where(index == lengths[:, None], self.codebook_size, target)
        target = target.masked_fill(index > lengths[:, None], -100)
        ce = F.cross_entropy(logits.float().transpose(1, 2), target, reduction='none')
        loss = (ce.sum(1) / (lengths + 1)).mean()
        accuracy = ((logits.argmax(-1) == target) & (target != -100)).sum() / (target != -100).sum()
        return loss, accuracy.detach(), context

    @torch.no_grad()
    def generate(self, condition, condition_mask, caps, temperature=0.0):
        """Batched free-running AR with no GT access and explicit per-row lengths."""
        if self.semantic_architecture in ('dream7b', 'native'):
            # Dream and Native are masked DLMs.  Preserve the FM conditioning
            # family saved by the training config: ``dlm_latent`` consumes the
            # final masked forward, while ``predicted_token_kv`` re-encodes the
            # committed ids.  ``gt_clean`` is mapped inside generate_dlm to the
            # only valid inference counterpart, predicted-token K/V.
            return self.generate_dlm(condition, condition_mask, caps, steps=2,
                                     temperature=temperature,
                                     conditioning=self.semantic_fm_conditioning)
        with evaluating(self.semantic), merged_lora_weights(
                self.semantic, enabled=condition.device.type == 'npu' and NPU_FUSED_OPS):
            prefix, mask = self.pack_prefix(condition.detach(), condition_mask)
            batch, prefix_width = mask.shape
            cap = int(caps.max().item())
            if cap < 1 or prefix_width + cap > self.semantic_spec.max_position_embeddings:
                raise ValueError('Invalid duration-derived AR cap')
            cache = StaticCache(prefix_width + cap)
            hidden, _ = self.semantic_forward(prefix, mask, cache=cache, causal=True)
            logits = self.s3_head(hidden[:, -1])
            codes = torch.zeros(batch, cap, dtype=torch.long, device=prefix.device)
            lengths = torch.zeros(batch, dtype=torch.long, device=prefix.device)
            ended = torch.zeros(batch, dtype=torch.bool, device=prefix.device)
            prefix_visible = F.pad(mask, (0, cap))
            masks = F.pad(mask, (0, cap))
            base_positions = mask.sum(1)
            for step in range(cap):
                token = logits.argmax(-1) if temperature <= 0 else torch.multinomial(
                    (logits.float() / temperature).softmax(-1), 1).squeeze(1)
                active = ~ended & (step < caps)
                is_code = active & token.ne(self.codebook_size)
                ended |= active & token.eq(self.codebook_size)
                codes[:, step] = torch.where(is_code, token, 0)
                lengths += is_code.long()
                masks[:, prefix_width + step] = is_code
                if not bool(is_code.any()):
                    break
                # Match teacher forcing/prefill precision. FP32 trainable
                # embeddings must not promote every cached residual to FP32.
                x = self.s3_embedding(token.clamp(max=self.codebook_size - 1))[:, None].to(prefix.dtype)
                hidden, _ = self.semantic_forward(x, masks[:, :prefix_width + step + 1],
                                                  (base_positions + step)[:, None], cache,
                                                  causal=True)
                logits = self.s3_head(hidden[:, -1])
            width = cache.width
            context = SemanticContext([(cache.keys[i][:, :, :width], cache.values[i][:, :, :width])
                                       for i in range(len(self.semantic.layers))],
                                      masks[:, :width], prefix_visible[:, :width])
        return codes, lengths, context, ~ended

    @torch.no_grad()
    def generate_dlm(self, condition, condition_mask, caps, steps=2, temperature=0.0,
                     conditioning=None):
        """Iterative Dream masked-DLM decoding with selectable FM context.

        ``caps`` is the duration-derived number of S3 positions to generate.
        All valid positions start as the learned S3 mask embedding.  Each DLM
        iteration predicts every masked position, commits the most confident
        subset, and feeds committed embeddings back on the next iteration.
        ``conditioning='dlm_latent'`` returns the K/V from the final masked
        denoising forward directly.  This intentionally keeps any remaining
        mask embeddings in the semantic latent.  ``conditioning=
        'predicted_token_kv'`` first obtains the discrete sequence and then
        re-encodes those predicted tokens with clean S3 embeddings.  Training
        selects the same source, so the FM train/inference path is explicit.
        """
        # Native Audio DLM uses the same masked bidirectional decoder and
        # S3-mask embedding protocol as the Dream semantic branch.  Its
        # checkpoint is scratch initialized, but the inference algorithm is
        # identical; keep both architectures on this explicit DLM path.
        if self.semantic_architecture not in ('dream7b', 'native'):
            raise ValueError(
                'generate_dlm requires semantic_architecture=dream7b or native'
            )
        conditioning = conditioning or self.semantic_fm_conditioning
        # ``gt_clean`` is a training-only compatibility mode.  Inference has
        # no clean S3 ids, so its only valid counterpart is predicted-token
        # re-encoding.
        if conditioning == 'gt_clean':
            conditioning = 'predicted_token_kv'
        if conditioning not in ('dlm_latent', 'predicted_token_kv'):
            raise ValueError('Dream DLM generation requires dlm_latent or predicted_token_kv conditioning')
        steps = int(steps)
        if steps < 1 or temperature < 0:
            raise ValueError('DLM steps must be positive and temperature nonnegative')
        caps = caps.to(device=condition.device, dtype=torch.long).view(-1)
        batch = int(condition.shape[0])
        if caps.shape[0] != batch or bool((caps < 1).any()):
            raise ValueError('caps must contain one positive token length per sample')
        width = int(caps.max().item())
        if condition.shape[1] + 1 + width > self.semantic_spec.max_position_embeddings:
            raise ValueError('DLM token cap exceeds semantic max_position_embeddings')
        valid = valid_mask(caps, width)
        target = torch.zeros((batch, width), dtype=torch.long, device=condition.device)
        masked = valid.clone()
        prefix, prefix_mask = self.pack_prefix(condition.detach(), condition_mask)
        prefix_width = prefix.shape[1]
        last_context = None
        with evaluating(self.semantic), merged_lora_weights(
                self.semantic, enabled=condition.device.type == 'npu' and NPU_FUSED_OPS):
            for step_idx in range(steps):
                token_embeds = self.s3_embedding(target.clamp(0, self.codebook_size - 1)).to(prefix.dtype)
                mask_embed = self.s3_mask_embedding.to(prefix.dtype).view(1, 1, -1)
                token_embeds = torch.where(masked[..., None], mask_embed, token_embeds)
                x = torch.cat((prefix, token_embeds), dim=1)
                mask = torch.cat((prefix_mask, valid), dim=1)
                hidden, kv = self.semantic_forward(x, mask, causal=False)
                last_context = SemanticContext(
                    kv, mask, F.pad(prefix_mask, (0, width)))
                logits = self.s3_head(hidden)
                aligned = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
                logits = aligned[:, prefix_width:prefix_width + width, :self.codebook_size].float()
                if temperature > 0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    prediction = torch.multinomial(probs.reshape(-1, self.codebook_size), 1).view(batch, width)
                else:
                    probs = torch.softmax(logits, dim=-1)
                    prediction = logits.argmax(-1)
                confidence = probs.gather(-1, prediction[..., None]).squeeze(-1)
                for row in range(batch):
                    positions = masked[row].nonzero(as_tuple=False).flatten()
                    if positions.numel() == 0:
                        continue
                    # Linear visible-token schedule.  The final iteration
                    # always commits every remaining position.
                    previous = int(caps[row].item() * step_idx / steps)
                    desired = int(caps[row].item() * (step_idx + 1) / steps)
                    count = positions.numel() if step_idx == steps - 1 else max(1, desired - previous)
                    count = min(count, positions.numel())
                    chosen = positions[torch.topk(confidence[row, positions], k=count).indices]
                    target[row, chosen] = prediction[row, chosen]
                    masked[row, chosen] = False
            # Defensive final fill for schedules with a zero-width early step.
            if bool(masked.any()):
                token_embeds = self.s3_embedding(target.clamp(0, self.codebook_size - 1)).to(prefix.dtype)
                token_embeds = torch.where(masked[..., None], mask_embed, token_embeds)
                final_mask = torch.cat((prefix_mask, valid), dim=1)
                hidden, kv = self.semantic_forward(torch.cat((prefix, token_embeds), dim=1),
                                                   final_mask, causal=False)
                last_context = SemanticContext(kv, final_mask, F.pad(prefix_mask, (0, width)))
                logits = self.s3_head(hidden)
                aligned = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
                prediction = aligned[:, prefix_width:prefix_width + width, :self.codebook_size].argmax(-1)
                target[masked] = prediction[masked]
            if conditioning == 'dlm_latent':
                if last_context is None:
                    raise RuntimeError('DLM did not produce a semantic latent')
                context = last_context
            else:
                # This is deliberately a second, differentiable-equivalent
                # representation of the predicted discrete sequence.  At
                # inference it is no-grad; training re-encodes the same token
                # ids with autograd in forward().
                _, context = self.encode_semantics(condition, condition_mask, target, caps, causal=False)
        return target, caps, context, torch.zeros(batch, dtype=torch.bool, device=condition.device)

    def velocity(self, state, noisy_mel, time, context, mel_mask, drop=None):
        flow_start = 0
        acoustic_mask = mel_mask
        # Match the SenSE CFM CFG convention: the null branch drops both
        # semantic/audio-token context and the observed noisy-Mel condition.
        # The flow state itself remains the variable being denoised.
        if drop is not None:
            noisy_mel = torch.where(drop[:, None, None],
                                    torch.zeros_like(noisy_mel), noisy_mel)
        if self.noisy_mel_layout == 'prefix':
            x = self.mel_in(state) + self.time_embedding(time)[:, None]
            if self.use_noisy_mel:
                # Only the flow segment receives a timestep embedding. The
                # observed Mel is fixed conditioning, never an ODE state.
                prefix = self.mel_in(noisy_mel)
                flow_start = prefix.shape[1]
                x = torch.cat((prefix, x), dim=1)
                acoustic_mask = torch.cat((mel_mask, mel_mask), dim=1)
        else:
            inputs = torch.cat((state, noisy_mel), dim=-1) if self.use_noisy_mel else state
            x = self.mel_in(inputs) + self.time_embedding(time)[:, None]
        # This semantic context (Whisper/BOS + S3) is independent of the noisy
        # Mel switch. Only CFG drop changes S3 visibility.
        # The legacy flag exists only to reproduce historical detached runs.
        # Joint training keeps the full path FM -> AR K/V -> semantic network.
        if not self.semantic_fm_grad:
            context = context.detached()
        visible = context.mask
        if drop is not None:
            visible = visible & (~drop[:, None] | context.prefix_mask)
        key_valid = torch.cat((visible, acoustic_mask), dim=1)
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        packed = (self.varlen_attention and NPU_VARLEN_ATTENTION and NPU_FUSED_OPS
                  and x.device.type == 'npu' and dtype in (torch.bfloat16, torch.float16)
                  and (self.a800_fast_path or not bool(key_valid.all())))
        plan = PackedAttentionPlan.from_masks(acoustic_mask, key_valid, fast=self.a800_fast_path) if packed else None
        attention_mask = None if packed else key_valid[:, None, None]
        if attention_mask is not None and x.device.type == 'npu':
            # Materialize once for all acoustic layers, as required by CANN.
            attention_mask = attention_mask.expand(-1, -1, x.shape[1], -1).contiguous()
        # Dropping S3 changes visibility, never RoPE positions.
        offsets = (positions_from_mask(acoustic_mask) if self.noisy_mel_layout == 'prefix'
                   else torch.arange(x.shape[1], device=x.device)[None])
        positions = context.mask.sum(1)[:, None] + offsets
        positions = rotary_factors(positions, self.acoustic_spec.head_dim, self.acoustic_spec.rope_theta, dtype,
            full_width=x.device.type == 'npu' and NPU_FUSED_OPS and NPU_FUSED_ROPE)
        for layer, (key, value) in zip(self.acoustic.layers, context.kv):
            if self.acoustic_gradient_checkpointing and self.training and torch.is_grad_enabled():
                def layer_fn(x, positions, attention_mask, key, value, block=layer):
                    return block(x, positions, attention_mask, context=(key, value),
                                 attention_plan=plan)[0]
                x = checkpoint(layer_fn, x, positions, attention_mask, key, value, use_reentrant=False)
            else:
                x = layer(x, positions, attention_mask, context=(key, value),
                          attention_plan=plan)[0]
        # No regression head/loss on the noisy prefix. Gradients still reach it
        # through the flow queries' attention to its keys and values.
        return self.mel_out(self.acoustic.norm(x[:, flow_start:]))

    def forward(self, batch, p_pred=0.2, p_drop=0.2, forced_modes=None, ntp_weight=1.0, fm_weight=1.0):
        condition, condition_mask = self.encode_condition(batch)
        generated = torch.zeros_like(batch['code_lengths'])
        truncated = torch.zeros(condition.shape[0], dtype=torch.bool, device=condition.device)
        if self.semantic_architecture in ('dream7b', 'native'):
            fast_frozen = self.semantic_mode == 'frozen' and not self.semantic_fm_grad
            if fast_frozen:
                # No semantic parameter or FM gradient is requested in this
                # ablation.  This also disables Dream checkpoint recompute and
                # LoRA dropout; ``train()`` keeps the branch in eval mode.
                with torch.no_grad():
                    semantic_loss, accuracy, masked_count, dlm_context = self.dlm(
                        condition, condition_mask, batch['codes'], batch['code_lengths'],
                        return_context=True, compute_loss=False)
            else:
                semantic_loss, accuracy, masked_count, dlm_context = self.dlm(
                    condition, condition_mask, batch['codes'], batch['code_lengths'],
                    return_context=True)
            if self.semantic_fm_conditioning == 'dlm_latent':
                # FM consumes the same final masked/denoising latent family
                # that generate_dlm returns at inference.  No clean-token
                # re-encoding is inserted in this variant.
                context = dlm_context
            elif self.semantic_fm_conditioning == 'predicted_token_kv':
                # Generate discrete tokens without a graph, then re-encode
                # those exact ids with autograd so FM can update Dream through
                # the predicted-token K/V path.  This is the training analogue
                # of inference.generate_dlm(..., predicted_token_kv).
                codes, lengths, _, capped = self.generate_dlm(
                    condition, condition_mask, batch['token_caps'],
                    # The no-grad decoder only needs ids here.  Avoid an
                    # unused no-grad re-encode; the following call is the one
                    # that supplies the trainable predicted-token K/V.
                    conditioning='dlm_latent')
                if self.semantic_fm_grad and torch.is_grad_enabled():
                    _, context = self.encode_semantics(
                        condition, condition_mask, codes, lengths, causal=False)
                else:
                    _, context = self.encode_semantics(
                        condition.detach(), condition_mask, codes, lengths, causal=False)
                generated, truncated = lengths, capped
            else:
                # Historical Dream Transfusion behavior: an oracle clean S3
                # pass conditions FM.  It remains available as an explicit
                # compatibility mode, but is not used by the two new configs.
                _, context = self.encode_semantics(
                    condition, condition_mask, batch['codes'], batch['code_lengths'], causal=False)
        else:
            semantic_loss, accuracy, context = self.ntp(
                condition, condition_mask, batch['codes'], batch['code_lengths'])
            masked_count = (batch['code_lengths'] + 1).sum().detach()
        modes = (sample_modes(condition.shape[0], p_pred, p_drop, condition.device)
                 if forced_modes is None else forced_modes.to(condition.device))
        if modes.shape != (condition.shape[0],) or bool(((modes < 0) | (modes > 2)).any()):
            raise ValueError('Modes must be a [batch] vector with values 0, 1 or 2')
        if (self.semantic_architecture in ('dream7b', 'native') and
                self.semantic_fm_conditioning == 'predicted_token_kv'):
            # Every non-null row above uses predicted-token K/V.  Relabel mode
            # 0 as predicted so per-mode metrics describe the actual source.
            modes = torch.where(modes == 2, modes, torch.ones_like(modes))
        selected = (modes == 1).nonzero().flatten()
        # The predicted-token Dream variant has already generated and
        # re-encoded every row above.  Qwen and explicit gt_clean Dream keep
        # the historical per-mode replacement behavior.
        if selected.numel() and not (
                self.semantic_architecture in ('dream7b', 'native') and
                self.semantic_fm_conditioning == 'predicted_token_kv'):
            codes, lengths, predicted, capped = self.generate(condition[selected], condition_mask[selected], batch['token_caps'][selected])
            if self.semantic_fm_grad and torch.is_grad_enabled():
                # Discrete sampling is non-differentiable. Re-encode its actual
                # tokens with autograd, rather than using the no-grad KV cache
                # or substituting GT tokens. Normal training dropout applies.
                del predicted
                _, predicted = self.encode_semantics(condition[selected], condition_mask[selected], codes, lengths)
            context = replace_context_rows(context, selected, predicted)
            generated[selected], truncated[selected] = lengths, capped
        clean = batch['clean_mel']
        time = torch.rand(clean.shape[0], device=clean.device)
        noise = torch.randn_like(clean)
        state = (1 - time[:, None, None]) * noise + time[:, None, None] * clean
        mel_mask = valid_mask(batch['mel_lengths'], clean.shape[1])
        prediction = self.velocity(state, batch['noisy_mel'], time, context, mel_mask, modes == 2)
        element_loss = (prediction.float() - (clean - noise).float()).square().mean(-1)
        per_sample = (element_loss * mel_mask).sum(1) / mel_mask.sum(1)
        fm = per_sample.mean()
        loss = ntp_weight * semantic_loss + fm_weight * fm
        # Keep ntp_loss/token_count aliases so historical training, validation,
        # and checkpoint tooling can read Qwen runs unchanged.  Dream runs
        # additionally expose the unambiguous DLM name (an alias for Qwen's
        # historical semantic loss, so generic metric consumers stay numeric).
        return loss, {'ntp_loss': semantic_loss.detach(), 'semantic_loss': semantic_loss.detach(),
                      'dlm_loss': semantic_loss.detach(),
                      'fm_loss': fm.detach(), 'token_accuracy': accuracy,
                      'token_count': masked_count,
                      'masked_token_count': masked_count,
                      'modes': modes.detach(), 'fm_per_sample': per_sample.detach(),
                      'generated_lengths': generated.detach(), 'generation_capped': truncated.detach()}

    @torch.no_grad()
    def sample_mel(self, noisy_mel, mel_lengths, context, steps=8, cfg_strength=0.5, seed=0):
        if steps < 1 or cfg_strength < 0:
            raise ValueError('steps must be positive and CFG strength nonnegative')
        with torch.random.fork_rng(devices=[]):
            # A dedicated CPU RNG gives reproducible noise without altering training RNG.
            rng = torch.Generator(device='cpu').manual_seed(seed)
            state = torch.randn(noisy_mel.shape, generator=rng).to(noisy_mel.device)
        mask = valid_mask(mel_lengths, noisy_mel.shape[1])
        for step in range(steps):
            time = torch.full((state.shape[0],), step / steps, device=state.device)
            velocity = self.velocity(state, noisy_mel, time, context, mask)
            if cfg_strength:
                null = self.velocity(state, noisy_mel, time, context, mask,
                                     torch.ones(state.shape[0], device=state.device, dtype=torch.bool))
                velocity = velocity + cfg_strength * (velocity - null)
            state = state + velocity.float() / steps
        return state.masked_fill(~mask[..., None], 0)


def build_model(cfg, device='cpu', load_weights=True, *, merge_frozen_lora=True):
    from .config import dream_spec, qwen_spec
    from .data import WhisperCondition
    opts = cfg['model']
    architecture = opts.get('semantic_architecture', 'qwen')
    if architecture == 'native_latent_cfm':
        from .continuous_latent_cfm import build_native_latent_cfm
        return build_native_latent_cfm(cfg, device)
    if architecture == 'ctc_latent_cfm':
        from .ctc_latent_cfm import build_ctc_latent_cfm
        return build_ctc_latent_cfm(cfg, device)
    if architecture == 'qwen':
        semantic_spec = acoustic_spec = qwen_spec(cfg['qwen_path'])
        semantic_branch = None
    elif architecture == 'dream7b':
        semantic_spec = dream_spec(cfg['dream_path'])
        from .layers import QwenSpec
        acoustic_spec = QwenSpec(
            hidden_size=opts['acoustic_hidden_size'],
            intermediate_size=opts['acoustic_intermediate_size'],
            num_hidden_layers=opts['acoustic_num_hidden_layers'],
            num_attention_heads=opts['acoustic_num_attention_heads'],
            num_key_value_heads=opts['acoustic_num_key_value_heads'],
            head_dim=opts['acoustic_head_dim'],
            rms_norm_eps=semantic_spec.rms_norm_eps,
            rope_theta=opts.get('acoustic_rope_theta', semantic_spec.rope_theta),
            max_position_embeddings=opts['acoustic_max_position_embeddings'],
        )
        requested_dtype = torch.bfloat16 if cfg['optim']['mixed_precision'] == 'bf16' else None
        print('TF_LOAD dream_begin', flush=True)
        semantic_branch = DreamSemanticBranch(os.environ.get('TRANSFUSION_DREAM_PATH', cfg['dream_path']), torch_dtype=requested_dtype,
                                              load_weights=load_weights)
        print('TF_LOAD dream_end', flush=True)
    else:
        # Native-162M is intentionally scratch initialized.  Reuse the local
        # Branch/KV implementation so the CFM loss remains differentiable
        # through the masked semantic latent.
        from .layers import QwenSpec
        semantic_spec = acoustic_spec = QwenSpec(
            hidden_size=opts['acoustic_hidden_size'],
            intermediate_size=opts['acoustic_intermediate_size'],
            num_hidden_layers=opts['acoustic_num_hidden_layers'],
            num_attention_heads=opts['acoustic_num_attention_heads'],
            num_key_value_heads=opts['acoustic_num_key_value_heads'],
            head_dim=opts['acoustic_head_dim'],
            rms_norm_eps=1e-6,
            rope_theta=opts.get('acoustic_rope_theta', 1000000.0),
            max_position_embeddings=opts['acoustic_max_position_embeddings'],
        )
        semantic_branch = None
        print('TF_LOAD native_scratch', flush=True)
    print('TF_LOAD whisper_begin', flush=True)
    encoder = WhisperCondition(semantic_spec.hidden_size, os.environ.get('TRANSFUSION_WHISPER_PATH', cfg['whisper_path']))
    print(f'TF_LOAD whisper_end {architecture}_begin', flush=True)
    model = Transfusion(acoustic_spec, semantic_spec=semantic_spec,
                        semantic_architecture=architecture, semantic_branch=semantic_branch,
                        codebook_size=opts['codebook_size'], mel_dim=opts['mel_dim'],
                        use_noisy_mel=opts['use_noisy_mel'],
                        noisy_mel_layout=opts.get('noisy_mel_layout', 'concat'),
                        semantic_fm_grad=opts.get('semantic_fm_grad', False),
                        semantic_fm_conditioning=opts.get('semantic_fm_conditioning', 'gt_clean'),
                        gradient_checkpointing=opts['gradient_checkpointing'],
                        semantic_gradient_checkpointing=opts.get('semantic_gradient_checkpointing'),
                        acoustic_gradient_checkpointing=opts.get('acoustic_gradient_checkpointing'),
                        a800_fast_path=opts.get('a800_fast_path', False),
                        varlen_attention=opts.get('varlen_attention', True), condition_encoder=encoder,
                        dream_skip_full_mask=opts.get('dream_skip_full_mask', False),
                        semantic_mask_ratio_min=opts.get('semantic_mask_ratio_min', 0.15),
                        semantic_mask_ratio_max=opts.get('semantic_mask_ratio_max', 0.95),
                        semantic_mask_ratio_schedule=opts.get('semantic_mask_ratio_schedule', 'cosine'),
                        semantic_mask_pattern=opts.get('semantic_mask_pattern', 'mixed'),
                        semantic_span_mask_min=opts.get('semantic_span_mask_min', 5),
                        semantic_span_mask_max=opts.get('semantic_span_mask_max', 50))
    if load_weights and architecture == 'qwen':
        model.load_qwen(os.environ.get('TRANSFUSION_QWEN_PATH', cfg['qwen_path']))
    print(f'TF_LOAD {architecture}_end', flush=True)
    model.configure_training(opts)
    # The historical TIMUSE checkpoint contains PEFT adapters for Dream's
    # semantic decoder plus unrelated condition/audio parameters.  Inject the
    # custom Transfusion adapters first, then copy only Dream layer A/B tensors
    # so they remain ordinary trainable LoRALinear parameters.
    timuse_lora_path = opts.get('timuse_lora_path')
    if load_weights and architecture == 'dream7b' and timuse_lora_path:
        timuse_lora_path = os.environ.get('TRANSFUSION_TIMUSE_LORA_PATH', timuse_lora_path)
        print('TF_LOAD timuse_lora_begin', flush=True)
        model.initialization['timuse_lora'] = load_timuse_lora(
            model.semantic, timuse_lora_path,
            trainable=opts.get('semantic_mode') == 'lora')
        print('TF_LOAD timuse_lora_end ' + str(model.initialization['timuse_lora']), flush=True)
    # Frozen transformer weights use bf16; all trainable parameters remain fp32.
    if cfg['optim']['mixed_precision'] == 'bf16':
        for branch in (model.semantic, model.acoustic):
            for parameter in branch.parameters():
                if not parameter.requires_grad:
                    parameter.data = parameter.data.to(torch.bfloat16)
        # Whisper LayerNorm explicitly computes in float32; preserve its frozen
        # weights in fp32 and let autocast handle encoder convolutions/linears.
    model = model.to(device)
    if load_weights and merge_frozen_lora and architecture == 'dream7b' and opts.get('semantic_mode') == 'frozen':
        merged = merge_frozen_lora_weights(model.semantic)
        print(f'TF_LOAD frozen_lora_merged modules={merged}', flush=True)
    return model
