"""Trainable AR/NAR Mixture-of-Transformers with joint semantic/acoustic gradients."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .layers import (Branch, StaticCache, TimestepEmbedding, set_branch_mode,
                     rotary_factors, RMSNorm, Attention)
from .fast_ops import PackedAttention, flash_functions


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


class Transfusion(nn.Module):
    def __init__(self, spec, *, codebook_size=4096, mel_dim=100, use_noisy_mel=True,
                 noisy_mel_layout='concat', semantic_fm_grad=True,
                 gradient_checkpointing=False, condition_encoder=None,
                 attention_backend='sdpa', fused_kernels=False):
        super().__init__()
        self.spec, self.codebook_size, self.mel_dim = spec, codebook_size, mel_dim
        self.use_noisy_mel = use_noisy_mel
        if noisy_mel_layout not in ('concat', 'prefix'):
            raise ValueError('noisy_mel_layout must be concat or prefix')
        self.noisy_mel_layout = noisy_mel_layout
        self.semantic_fm_grad = semantic_fm_grad
        self.gradient_checkpointing = gradient_checkpointing
        self.semantic = Branch(spec)
        self.acoustic = Branch(spec)
        # The last input embedding is BOS; the last output class is EOS.
        # They are distinct parameters and EOS is never fed back as a speech code.
        self.s3_embedding = nn.Embedding(codebook_size + 1, spec.hidden_size)
        self.s3_head = nn.Linear(spec.hidden_size, codebook_size + 1, bias=False)
        # Keep feature concatenation available for existing checkpoints. Prefix
        # conditioning shares the 100-D projection with the flow segment.
        feature_concat = use_noisy_mel and noisy_mel_layout == 'concat'
        self.mel_in = nn.Linear(mel_dim * (2 if feature_concat else 1), spec.hidden_size)
        self.mel_out = nn.Linear(spec.hidden_size, mel_dim)
        self.time_embedding = TimestepEmbedding(spec.hidden_size)
        self.condition_encoder = condition_encoder
        self.initialization = {}
        self.configure_kernels(attention_backend, fused_kernels)

    def configure_kernels(self, attention_backend='sdpa', fused_kernels=False):
        if attention_backend not in ('sdpa', 'flash'):
            raise ValueError('attention_backend must be sdpa or flash')
        self.attention_backend = attention_backend
        self.fused_kernels = bool(fused_kernels)
        for module in self.modules():
            if isinstance(module, (RMSNorm, Attention)):
                module.fused = self.fused_kernels

    def use_flash(self, x):
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        enabled = self.attention_backend == 'flash' and x.is_cuda and dtype in (torch.float16, torch.bfloat16)
        if enabled:
            flash_functions()  # Fail clearly rather than silently change backend.
        return enabled

    def load_qwen(self, directory):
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
        for name in ('semantic', 'acoustic'):
            set_branch_mode(getattr(self, name), cfg[name + '_mode'], cfg['lora_rank'],
                            cfg['lora_alpha'], cfg['lora_dropout'])

    def named_branch_parameters(self):
        groups = {'semantic': [], 'acoustic': []}
        semantic_roots = {'semantic', 's3_embedding', 's3_head', 'condition_encoder'}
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

    def semantic_forward(self, x, mask, positions=None, cache=None):
        if positions is None:
            positions = positions_from_mask(mask)
        if cache is None and self.use_flash(x):
            attention_mask = PackedAttention.from_masks(mask, mask, causal=True)
        elif cache is None:
            causal = torch.arange(x.shape[1], device=x.device)[:, None] >= torch.arange(x.shape[1], device=x.device)[None]
            attention_mask = causal[None, None] & mask[:, None, None]
        else:
            qpos = torch.arange(cache.start, cache.start + x.shape[1], device=x.device)
            causal = qpos[:, None] >= torch.arange(mask.shape[1], device=x.device)[None]
            attention_mask = causal[None, None] & mask[:, None, None]
        # Every layer and both Q/K share positions. Compute trig once per sequence.
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        positions = rotary_factors(positions, self.spec.head_dim, self.spec.rope_theta, dtype)
        kv = []
        for i, layer in enumerate(self.semantic.layers):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and cache is None:
                x, k, v = checkpoint(layer, x, positions, attention_mask, use_reentrant=False)
            else:
                x, k, v = layer(x, positions, attention_mask, cache=cache, layer_idx=i)
            kv.append((k, v))
        if cache is not None:
            cache.advance()
        return self.semantic.norm(x), kv

    def encode_semantics(self, condition, condition_mask, codes, lengths):
        """Differentiable causal pass over observed or previously generated codes."""
        prefix, prefix_mask = self.pack_prefix(condition, condition_mask)
        code_mask = valid_mask(lengths, codes.shape[1])
        x = torch.cat((prefix, self.s3_embedding(codes.clamp(0, self.codebook_size - 1)).to(prefix.dtype)), dim=1)
        mask = torch.cat((prefix_mask, code_mask), dim=1)
        hidden, kv = self.semantic_forward(x, mask)
        context = SemanticContext(kv, mask, F.pad(prefix_mask, (0, codes.shape[1])))
        return hidden, context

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
        with evaluating(self.semantic):
            prefix, mask = self.pack_prefix(condition.detach(), condition_mask)
            batch, prefix_width = mask.shape
            cap = int(caps.max().item())
            if cap < 1 or prefix_width + cap > self.spec.max_position_embeddings:
                raise ValueError('Invalid duration-derived AR cap')
            cache = StaticCache(prefix_width + cap)
            hidden, _ = self.semantic_forward(prefix, mask, cache=cache)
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
                                                  (base_positions + step)[:, None], cache)
                logits = self.s3_head(hidden[:, -1])
            width = cache.width
            context = SemanticContext([(cache.keys[i][:, :, :width], cache.values[i][:, :, :width])
                                       for i in range(len(self.semantic.layers))],
                                      masks[:, :width], prefix_visible[:, :width])
        return codes, lengths, context, ~ended

    def velocity(self, state, noisy_mel, time, context, mel_mask, drop=None):
        flow_start = 0
        acoustic_mask = mel_mask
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
        key_mask = torch.cat((visible, acoustic_mask), dim=1)
        attention_mask = (PackedAttention.from_masks(acoustic_mask, key_mask)
                          if self.use_flash(x) else key_mask[:, None, None])
        # Dropping S3 changes visibility, never RoPE positions.
        offsets = (positions_from_mask(acoustic_mask) if self.noisy_mel_layout == 'prefix'
                   else torch.arange(x.shape[1], device=x.device)[None])
        positions = context.mask.sum(1)[:, None] + offsets
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        positions = rotary_factors(positions, self.spec.head_dim, self.spec.rope_theta, dtype)
        for layer, (key, value) in zip(self.acoustic.layers, context.kv):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                def layer_fn(x, positions, attention_mask, key, value, block=layer):
                    return block(x, positions, attention_mask, context=(key, value))[0]
                x = checkpoint(layer_fn, x, positions, attention_mask, key, value, use_reentrant=False)
            else:
                x = layer(x, positions, attention_mask, context=(key, value))[0]
        # No regression head/loss on the noisy prefix. Gradients still reach it
        # through the flow queries' attention to its keys and values.
        return self.mel_out(self.acoustic.norm(x[:, flow_start:]))

    def forward(self, batch, p_pred=0.2, p_drop=0.2, forced_modes=None, ntp_weight=1.0, fm_weight=1.0):
        condition, condition_mask = self.encode_condition(batch)
        ntp, accuracy, context = self.ntp(condition, condition_mask, batch['codes'], batch['code_lengths'])
        modes = (sample_modes(condition.shape[0], p_pred, p_drop, condition.device)
                 if forced_modes is None else forced_modes.to(condition.device))
        if modes.shape != (condition.shape[0],) or bool(((modes < 0) | (modes > 2)).any()):
            raise ValueError('Modes must be a [batch] vector with values 0, 1 or 2')
        selected = (modes == 1).nonzero().flatten()
        generated = torch.zeros_like(batch['code_lengths'])
        truncated = torch.zeros_like(modes, dtype=torch.bool)
        if selected.numel():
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
        loss = ntp_weight * ntp + fm_weight * fm
        return loss, {'ntp_loss': ntp.detach(), 'fm_loss': fm.detach(), 'token_accuracy': accuracy,
                      'token_count': (batch['code_lengths'] + 1).sum().detach(),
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


def build_model(cfg, device='cpu', load_weights=True):
    from .config import qwen_spec
    from .data import WhisperCondition
    spec = qwen_spec(cfg['qwen_path'])
    opts = cfg['model']
    print('TF_LOAD whisper_begin', flush=True)
    encoder = WhisperCondition(spec.hidden_size, os.environ.get('TRANSFUSION_WHISPER_PATH', cfg['whisper_path']))
    print('TF_LOAD whisper_end qwen_begin', flush=True)
    model = Transfusion(spec, codebook_size=opts['codebook_size'], mel_dim=opts['mel_dim'],
                        use_noisy_mel=opts['use_noisy_mel'],
                        noisy_mel_layout=opts.get('noisy_mel_layout', 'concat'),
                        semantic_fm_grad=opts.get('semantic_fm_grad', False),
                        gradient_checkpointing=opts['gradient_checkpointing'], condition_encoder=encoder,
                        attention_backend=opts.get('attention_backend', 'sdpa'),
                        fused_kernels=opts.get('fused_kernels', False))
    if load_weights:
        model.load_qwen(os.environ.get('TRANSFUSION_QWEN_PATH', cfg['qwen_path']))
    print('TF_LOAD qwen_end', flush=True)
    model.configure_training(opts)
    # Frozen transformer weights use bf16; all trainable parameters remain fp32.
    if cfg['optim']['mixed_precision'] == 'bf16':
        for branch in (model.semantic, model.acoustic):
            for parameter in branch.parameters():
                if not parameter.requires_grad:
                    parameter.data = parameter.data.to(torch.bfloat16)
        # Whisper LayerNorm explicitly computes in float32; preserve its frozen
        # weights in fp32 and let autocast handle encoder convolutions/linears.
    return model.to(device)
