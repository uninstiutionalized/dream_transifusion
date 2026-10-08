"""Two-weight Qwen3 MoT Transfusion model for end-to-end GSE.

The model keeps a semantic/autoregressive Qwen3 branch and an acoustic/flow
Qwen3 branch as separate parameter sets.  The branches meet only in the
attention operation: acoustic queries can attend to the complete semantic
prefix and all acoustic positions, while semantic queries use causal semantic
attention and cannot see acoustic positions.

The public training interface is deliberately representation-agnostic on the
continuous side.  For the current S3/SenSE setup, ``flow_dim=100`` matches the
100-band 24 kHz mel representation used by SenSE.  A different continuous
latent can be used by changing ``flow_dim`` without changing the MoT block.

This module has no dependency on the Qwen3 implementation shipped by a
particular Transformers version.  It reads the Qwen3 JSON configuration and
Safetensors weights directly, which keeps the project training environment
(currently Transformers 4.46) usable with the local Qwen3 checkpoint.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


IGNORE_INDEX = -100


@dataclass
class MoTTransfusionConfig:
    """Configuration for the two-branch Qwen3 MoT model."""

    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 32768
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    attention_dropout: float = 0.0
    attention_bias: bool = False
    s3_vocab_size: int = 4096
    semantic_bos_token_id: int = 151643
    flow_dim: int = 100
    ntp_loss_weight: float = 1.0
    flow_loss_weight: float = 1.0
    flow_mode: str = "gaussian"

    @classmethod
    def from_qwen_config(cls, path: str | Path, **overrides) -> "MoTTransfusionConfig":
        path = Path(path)
        config_path = path / "config.json" if path.is_dir() else path
        data = json.loads(config_path.read_text(encoding="utf-8"))
        if data.get("model_type") != "qwen3" or data.get("rope_scaling") or data.get("use_sliding_window"):
            raise ValueError("Expected dense Qwen3 with default RoPE and full attention")
        values = {
            key: data[key]
            for key in (
                "vocab_size",
                "hidden_size",
                "intermediate_size",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "max_position_embeddings",
                "rope_theta",
                "rms_norm_eps",
                "hidden_act",
                "attention_dropout",
                "attention_bias",
            )
            if key in data
        }
        values.update(overrides)
        return cls(**values)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class SwiGLU(nn.Module):
    def __init__(self, config: MoTTransfusionConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, config: MoTTransfusionConfig):
        super().__init__()
        self.theta = config.rope_theta
        self.head_dim = config.head_dim
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.LongTensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # Reconstruct in FP32: model.to(bfloat16) must not round RoPE frequencies.
        with torch.autocast(device_type=position_ids.device.type, enabled=False):
            inv = self.theta ** (-torch.arange(0, self.head_dim, 2, device=position_ids.device,
                                               dtype=torch.float32) / self.head_dim)
            freqs = position_ids.float()[..., None] * inv
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(dtype), emb.sin().to(dtype)


class Qwen3Attention(nn.Module):
    """Qwen3 attention projections, with externally supplied joint K/V."""

    def __init__(self, config: MoTTransfusionConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = config.head_dim
        self.dropout = config.attention_dropout
        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def project(
        self,
        x: torch.Tensor,
        position_ids: torch.LongTensor,
        rotary: RotaryEmbedding,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        cos, sin = rotary(position_ids, q.dtype)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        return q, k, v

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Explicit repetition is compatible with PyTorch versions that predate
        # SDPA's enable_gqa argument and makes the joint K/V layout obvious.
        if self.num_key_value_groups != 1:
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        return out.transpose(1, 2).contiguous().view(q.shape[0], q.shape[2], -1)


class Qwen3Branch(nn.Module):
    """One independently weighted Qwen3 decoder backbone."""

    def __init__(self, config: MoTTransfusionConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3Block(config)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary = RotaryEmbedding(config)

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        config: MoTTransfusionConfig,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Qwen3Branch":
        """Load the Qwen3 base weights into one branch.

        The released checkpoint has tied input/output embeddings and therefore
        contains no ``lm_head`` tensor.  The semantic S3 head is created by the
        parent model; all decoder weights are copied here by their native names.
        """
        from safetensors import safe_open

        path = Path(path)
        weight_path = path / "model.safetensors"
        if not weight_path.is_file():
            raise FileNotFoundError(f"Expected a single model.safetensors file under {path}")
        branch = cls(config)
        target = branch.state_dict()
        with safe_open(str(weight_path), framework="pt", device="cpu") as source:
            missing = []
            loaded = set()
            for source_name in source.keys():
                if not source_name.startswith("model."):
                    continue
                target_name = source_name[len("model.") :]
                if target_name not in target:
                    missing.append(source_name)
                    continue
                value = source.get_tensor(source_name)
                if value.shape != target[target_name].shape:
                    raise ValueError(f"Qwen3 shape mismatch for {source_name}")
                target[target_name].copy_(value)
                loaded.add(target_name)
        if missing or loaded != set(target):
            raise KeyError(f"Qwen3 weight mismatch: unexpected={missing[:5]}, missing={sorted(set(target)-loaded)[:5]}")
        branch.to(dtype=dtype)
        return branch


class Qwen3Block(nn.Module):
    """A regular Qwen3 decoder block used independently by each branch."""

    def __init__(self, config: MoTTransfusionConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Qwen3Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLU(config)


@dataclass
class MoTTransfusionOutput:
    semantic_logits: torch.Tensor
    flow_velocity: torch.Tensor
    ntp_loss: Optional[torch.Tensor]
    flow_loss: Optional[torch.Tensor]
    loss: Optional[torch.Tensor]
    semantic_hidden: torch.Tensor
    acoustic_hidden: torch.Tensor
    flow_time: torch.Tensor


def _valid_mask(mask: Optional[torch.Tensor], batch: int, length: int, device: torch.device) -> torch.BoolTensor:
    if mask is None:
        return torch.ones(batch, length, dtype=torch.bool, device=device)
    if mask.shape != (batch, length):
        raise ValueError(f"Expected mask {(batch, length)}, got {tuple(mask.shape)}")
    return mask.to(device=device, dtype=torch.bool)


def _bool_to_additive(mask: torch.BoolTensor, dtype: torch.dtype) -> torch.Tensor:
    # SDPA accepts [B, 1, Q, K] additive masks and keeps the broadcast explicit.
    return torch.zeros(mask.shape, dtype=dtype, device=mask.device).masked_fill(~mask, float("-inf"))


class MoTTransfusion(nn.Module):
    """Two-weight Qwen3 MoT with S3 NTP and acoustic conditional flow matching.

    ``semantic_input_ids`` is a teacher-forced sequence.  It may contain the
    configured BOS ID followed by S3 IDs; ``semantic_labels`` uses S3 IDs and
    ``-100`` for positions that should not contribute to NTP.  The model
    returns S3 logits and a flow velocity over the supplied acoustic sequence.

    ``condition_embeds`` is an optional continuous prefix, normally produced by
    the existing GSE condition encoder.  It is prepended to the semantic branch
    and therefore becomes visible to the acoustic branch through attention.
    """

    def __init__(
        self,
        config: MoTTransfusionConfig,
        *,
        semantic_branch: Qwen3Branch | None = None,
        acoustic_branch: Qwen3Branch | None = None,
    ):
        super().__init__()
        if config.flow_mode not in {"gaussian", "noisy_bridge"}:
            raise ValueError(f"Unknown flow mode: {config.flow_mode}")
        self.config = config
        self.semantic_branch = semantic_branch or Qwen3Branch(config)
        self.acoustic_branch = acoustic_branch or Qwen3Branch(config)
        self.semantic_head = nn.Linear(config.hidden_size, config.s3_vocab_size, bias=False)
        self.flow_in = nn.Linear(config.flow_dim, config.hidden_size, bias=False)
        self.flow_out = nn.Linear(config.hidden_size, config.flow_dim, bias=False)
        self.noisy_flow_proj = nn.Linear(config.flow_dim, config.hidden_size, bias=False)
        self.gradient_checkpointing = False
        self.time_mlp = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size, bias=False),
            nn.SiLU(),
            nn.Linear(config.hidden_size, config.hidden_size, bias=False),
        )
        # Preserve common-module RNG initialization across the two recipes,
        # then remove the unused condition projection entirely in bridge mode.
        if config.flow_mode == "noisy_bridge":
            del self.noisy_flow_proj

        # Raw-core compatibility initialization. The waveform training adapter
        # calls use_s3_io() to replace text I/O with new S3 embeddings and head.
        with torch.no_grad():
            rows = self.semantic_branch.embed_tokens.weight[: config.s3_vocab_size]
            self.semantic_head.weight.copy_(rows)

    @classmethod
    def from_pretrained(
        cls,
        qwen_path: str | Path,
        *,
        dtype: torch.dtype = torch.bfloat16,
        flow_dim: int = 100,
        s3_vocab_size: int = 4096,
        ntp_loss_weight: float = 1.0,
        flow_loss_weight: float = 1.0,
        **config_overrides,
    ) -> "MoTTransfusion":
        config = MoTTransfusionConfig.from_qwen_config(
            qwen_path,
            flow_dim=flow_dim,
            s3_vocab_size=s3_vocab_size,
            ntp_loss_weight=ntp_loss_weight,
            flow_loss_weight=flow_loss_weight,
            **config_overrides,
        )
        semantic = Qwen3Branch.from_pretrained(qwen_path, config, dtype=dtype)
        acoustic = Qwen3Branch.from_pretrained(qwen_path, config, dtype=dtype)
        model = cls(config, semantic_branch=semantic, acoustic_branch=acoustic)
        model.to(dtype=dtype)
        return model

    @property
    def device(self) -> torch.device:
        return self.semantic_branch.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.semantic_branch.embed_tokens.weight.dtype

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing = True

    def use_s3_io(self):
        """Replace unused text I/O with new S3 embeddings; retain both Qwen decoders."""
        self.config.semantic_bos_token_id = self.config.s3_vocab_size
        self.semantic_branch.embed_tokens = nn.Embedding(
            self.config.s3_vocab_size + 1, self.config.hidden_size,
            device=self.device, dtype=self.dtype)
        nn.init.normal_(self.semantic_branch.embed_tokens.weight, std=0.02)
        nn.init.normal_(self.semantic_head.weight, std=0.02)
        # Continuous inputs never use the acoustic text table (or a language head).
        del self.acoustic_branch.embed_tokens

    def prepare_semantic_teacher_forcing(
        self,
        s3_tokens: torch.LongTensor,
        token_lengths: Optional[torch.LongTensor] = None,
    ) -> tuple[torch.LongTensor, torch.LongTensor, torch.BoolTensor]:
        """Pack ``BOS + S3 history`` and shifted NTP labels.

        ``s3_tokens`` is a padded ``[B, L]`` tensor in ``[0, s3_vocab_size)``.
        The returned label at the BOS position is ignored; padding is ignored
        as well.  This helper keeps the S3 target convention out of the trainer.
        """
        if s3_tokens.ndim != 2:
            raise ValueError(f"Expected s3_tokens [B, L], got {tuple(s3_tokens.shape)}")
        tokens = s3_tokens.to(device=self.device, dtype=torch.long)
        batch, length = tokens.shape
        if token_lengths is None:
            lengths = torch.full((batch,), length, device=self.device, dtype=torch.long)
        else:
            lengths = token_lengths.to(device=self.device, dtype=torch.long).reshape(batch)
            if ((lengths < 1) | (lengths > length)).any():
                raise ValueError("Invalid S3 token lengths")
        valid = torch.arange(length, device=self.device)[None] < lengths[:, None]
        if ((tokens[valid] < 0) | (tokens[valid] >= self.config.s3_vocab_size)).any():
            raise ValueError("S3 tokens are outside the configured codebook")
        tokens = tokens.masked_fill(~valid, 0)
        bos = torch.full(
            (batch, 1),
            self.config.semantic_bos_token_id,
            device=self.device,
            dtype=torch.long,
        )
        input_ids = torch.cat((bos, tokens), dim=1)
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        labels[:, 1:] = tokens.masked_fill(~valid, IGNORE_INDEX)
        attention = torch.cat((torch.ones(batch, 1, device=self.device, dtype=torch.bool), valid), dim=1)
        return input_ids, labels, attention

    def _time_embedding(self, time: torch.Tensor) -> torch.Tensor:
        half = self.config.hidden_size // 2
        frequencies = torch.exp(
            -math.log(10_000.0)
            * torch.arange(half, device=time.device, dtype=torch.float32)
            / max(1, half)
        )
        args = time.float().unsqueeze(-1) * frequencies.unsqueeze(0)
        embedding = torch.cat((args.cos(), args.sin()), dim=-1)
        if embedding.shape[-1] < self.config.hidden_size:
            embedding = F.pad(embedding, (0, self.config.hidden_size - embedding.shape[-1]))
        return self.time_mlp(embedding[..., : self.config.hidden_size].to(self.dtype))

    def _build_masks(
        self,
        semantic_valid: torch.BoolTensor,
        acoustic_valid: torch.BoolTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, semantic_len = semantic_valid.shape
        acoustic_len = acoustic_valid.shape[1]
        device = semantic_valid.device
        semantic_keys = semantic_valid[:, None, None, :].expand(batch, 1, semantic_len, semantic_len)
        semantic_causal = torch.tril(
            torch.ones(semantic_len, semantic_len, dtype=torch.bool, device=device)
        )[None, None]
        semantic_mask = semantic_keys & semantic_causal
        semantic_mask = F.pad(semantic_mask, (0, acoustic_len), value=False)

        all_keys = torch.cat((semantic_valid, acoustic_valid), dim=1)
        acoustic_mask = all_keys[:, None, None, :].expand(batch, 1, acoustic_len, semantic_len + acoustic_len)
        return (
            _bool_to_additive(semantic_mask, self.dtype),
            _bool_to_additive(acoustic_mask, self.dtype),
        )

    def _joint_attention_layer(
        self,
        semantic: torch.Tensor,
        acoustic: torch.Tensor,
        semantic_position_ids: torch.LongTensor,
        acoustic_position_ids: torch.LongTensor,
        semantic_mask: torch.Tensor,
        acoustic_mask: torch.Tensor,
        layer_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_block = self.semantic_branch.layers[layer_index]
        a_block = self.acoustic_branch.layers[layer_index]
        s_norm = s_block.input_layernorm(semantic)
        a_norm = a_block.input_layernorm(acoustic)
        s_q, s_k, s_v = s_block.self_attn.project(s_norm, semantic_position_ids, self.semantic_branch.rotary)
        a_q, a_k, a_v = a_block.self_attn.project(a_norm, acoustic_position_ids, self.acoustic_branch.rotary)
        joint_k = torch.cat((s_k, a_k), dim=2)
        joint_v = torch.cat((s_v, a_v), dim=2)

        # This is the only cross-branch operation.  Semantic queries receive
        # only the semantic prefix; acoustic queries receive semantic + acoustic
        # keys and values with no temporal causal restriction.
        s_attn = s_block.self_attn.attend(s_q, joint_k, joint_v, semantic_mask)
        a_attn = a_block.self_attn.attend(a_q, joint_k, joint_v, acoustic_mask)
        semantic = semantic + s_block.self_attn.o_proj(s_attn)
        acoustic = acoustic + a_block.self_attn.o_proj(a_attn)
        semantic = semantic + s_block.mlp(s_block.post_attention_layernorm(semantic))
        acoustic = acoustic + a_block.mlp(a_block.post_attention_layernorm(acoustic))
        return semantic, acoustic

    def _prepare_semantic(
        self,
        semantic_input_ids: torch.LongTensor,
        condition_embeds: Optional[torch.Tensor],
        semantic_attention_mask: Optional[torch.Tensor],
        condition_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.BoolTensor, int]:
        semantic_input_ids = semantic_input_ids.to(device=self.device, dtype=torch.long)
        batch, length = semantic_input_ids.shape
        semantic = self.semantic_branch.embed_tokens(semantic_input_ids)
        token_mask = _valid_mask(semantic_attention_mask, batch, length, self.device)
        prefix_len = 0
        if condition_embeds is not None:
            condition = condition_embeds.to(device=self.device, dtype=self.dtype)
            if condition.ndim != 3 or condition.shape[0] != batch or condition.shape[2] != self.config.hidden_size:
                raise ValueError(
                    "condition_embeds must have shape [B, condition_frames, hidden_size] "
                    f"with hidden_size={self.config.hidden_size}"
                )
            prefix_len = condition.shape[1]
            prefix_mask = _valid_mask(condition_mask, batch, prefix_len, self.device)
            semantic = torch.cat((condition, semantic), dim=1)
            token_mask = torch.cat((prefix_mask, token_mask), dim=1)
        return semantic, token_mask, prefix_len

    def _flow_inputs(
        self,
        flow_state: torch.Tensor,
        flow_time: torch.Tensor,
    ) -> torch.Tensor:
        if flow_state.ndim != 3 or flow_state.shape[-1] != self.config.flow_dim:
            raise ValueError(
                f"flow_state must have shape [B, frames, {self.config.flow_dim}], got {tuple(flow_state.shape)}"
            )
        state = flow_state.to(device=self.device, dtype=self.dtype)
        time = flow_time.to(device=self.device, dtype=self.dtype).reshape(-1)
        if time.numel() == 1:
            time = time.expand(state.shape[0])
        if time.numel() != state.shape[0]:
            raise ValueError("flow_time must be scalar or have one value per batch row")
        time_embedding = self._time_embedding(time)[:, None, :]
        return self.flow_in(state) + time_embedding

    def _losses(
        self,
        semantic_logits: torch.Tensor,
        semantic_labels: Optional[torch.Tensor],
        flow_velocity: torch.Tensor,
        flow_target_velocity: Optional[torch.Tensor],
        flow_mask: torch.BoolTensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        ntp_loss = None
        if semantic_labels is not None:
            labels = semantic_labels.to(device=self.device, dtype=torch.long)
            if labels.shape != semantic_logits.shape[:2]:
                raise ValueError(
                    f"semantic_labels must match token logits {tuple(semantic_logits.shape[:2])}, got {tuple(labels.shape)}"
                )
            if labels.shape[1] < 2:
                raise ValueError("Need at least two teacher-forced semantic positions for NTP")
            ntp_loss = F.cross_entropy(
                semantic_logits[:, :-1].float().reshape(-1, semantic_logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
            ntp_loss = ntp_loss / (labels[:, 1:] != IGNORE_INDEX).sum().clamp_min(1)

        flow_loss = None
        if flow_target_velocity is not None:
            if flow_target_velocity.shape != flow_velocity.shape:
                raise ValueError("flow target velocity must have the same shape as flow_velocity")
            per_frame = (flow_velocity.float() - flow_target_velocity.float()).square().mean(dim=-1)
            valid = flow_mask.to(device=per_frame.device, dtype=torch.bool)
            denominator = valid.sum().clamp_min(1)
            flow_loss = per_frame.masked_select(valid).sum() / denominator

        total = None
        if ntp_loss is not None or flow_loss is not None:
            total = semantic_logits.new_zeros((), dtype=torch.float32)
            if ntp_loss is not None:
                total = total + self.config.ntp_loss_weight * ntp_loss.float()
            if flow_loss is not None:
                total = total + self.config.flow_loss_weight * flow_loss.float()
        return ntp_loss, flow_loss, total

    def forward(
        self,
        *,
        semantic_input_ids: torch.LongTensor,
        semantic_labels: Optional[torch.LongTensor] = None,
        flow_target: Optional[torch.Tensor] = None,
        flow_state: Optional[torch.Tensor] = None,
        flow_time: Optional[torch.Tensor] = None,
        flow_noise: Optional[torch.Tensor] = None,
        flow_source: Optional[torch.Tensor] = None,
        condition_embeds: Optional[torch.Tensor] = None,
        semantic_attention_mask: Optional[torch.Tensor] = None,
        condition_mask: Optional[torch.Tensor] = None,
        flow_attention_mask: Optional[torch.Tensor] = None,
        noisy_flow_condition: Optional[torch.Tensor] = None,
    ) -> MoTTransfusionOutput:
        """Run teacher-forced NTP and/or a flow velocity evaluation.

        For Gaussian flow the source is noise; noisy_bridge uses flow_source
        (degraded mel) only to construct x_t and the velocity target, never as
        a second network condition. For inference, pass
        ``flow_state`` and ``flow_time`` instead; no flow loss is then returned.
        """
        if flow_target is not None and flow_state is not None:
            raise ValueError("Pass flow_target or flow_state, not both")
        bridge = self.config.flow_mode == "noisy_bridge"
        if bridge and (flow_noise is not None or noisy_flow_condition is not None):
            raise ValueError("Bridge flow uses degraded mel as flow_source, without noise or additive conditioning")
        if flow_source is not None and (not bridge or flow_target is None):
            raise ValueError("flow_source is only used to construct the bridge training path")
        semantic, semantic_valid, prefix_len = self._prepare_semantic(
            semantic_input_ids,
            condition_embeds,
            semantic_attention_mask,
            condition_mask,
        )
        batch = semantic.shape[0]
        if flow_target is not None:
            target = flow_target.to(device=self.device, dtype=torch.float32)
            if target.ndim != 3 or target.shape[0] != batch or target.shape[-1] != self.config.flow_dim:
                raise ValueError(
                    f"flow_target must have shape [B, frames, {self.config.flow_dim}]"
                )
            if flow_time is None:
                flow_time = torch.rand(batch, device=self.device, dtype=torch.float32)
            else:
                flow_time = torch.as_tensor(flow_time, device=self.device, dtype=torch.float32).reshape(-1)
                if flow_time.numel() == 1:
                    flow_time = flow_time.expand(batch)
            if flow_time.numel() != batch or not torch.isfinite(flow_time).all() or ((flow_time < 0) | (flow_time > 1)).any():
                raise ValueError("flow_time must contain one value in [0,1] per sample")
            if bridge:
                if flow_source is None or flow_source.shape != target.shape:
                    raise ValueError("Bridge training requires aligned degraded mel as flow_source")
                source = flow_source.to(device=self.device, dtype=torch.float32)
            elif flow_noise is None:
                source = torch.randn_like(target)
            else:
                source = flow_noise.to(device=self.device, dtype=torch.float32)
                if source.shape != target.shape:
                    raise ValueError("flow_noise must have the same shape as flow_target")
            flow_state = (1.0 - flow_time[:, None, None]) * source + flow_time[:, None, None] * target
            target_velocity = target - source
        else:
            if flow_state is None:
                raise ValueError("Pass flow_target for training or flow_state for inference")
            if flow_time is None:
                raise ValueError("flow_time is required when flow_state is passed")
            flow_state = flow_state.to(device=self.device, dtype=self.dtype)
            flow_time = torch.as_tensor(flow_time, device=self.device, dtype=torch.float32).reshape(-1)
            if flow_time.numel() == 1:
                flow_time = flow_time.expand(batch)
            target_velocity = None

        if flow_time.numel() != batch or not torch.isfinite(flow_time).all() or ((flow_time < 0) | (flow_time > 1)).any():
            raise ValueError("flow_time must contain one value in [0,1] per sample")

        acoustic = self._flow_inputs(flow_state, flow_time)
        flow_mask = _valid_mask(flow_attention_mask, batch, acoustic.shape[1], self.device)
        if noisy_flow_condition is not None:
            if noisy_flow_condition.shape != flow_state.shape:
                raise ValueError("Noisy mel condition must match the flow state")
            noisy = noisy_flow_condition.to(device=self.device, dtype=self.dtype)
            acoustic = acoustic + self.noisy_flow_proj(noisy.masked_fill(~flow_mask[..., None], 0))
        acoustic = acoustic.masked_fill(~flow_mask[..., None], 0)
        semantic = semantic.masked_fill(~semantic_valid[..., None], 0)
        total_positions = semantic.shape[1] + acoustic.shape[1]
        if total_positions > self.config.max_position_embeddings:
            raise ValueError(
                f"Joint semantic/acoustic sequence has {total_positions} positions, "
                f"exceeding max_position_embeddings={self.config.max_position_embeddings}"
            )
        semantic_position_ids = (semantic_valid.long().cumsum(-1) - 1).clamp_min(0)
        acoustic_position_ids = (flow_mask.long().cumsum(-1) - 1).clamp_min(0) + semantic_valid.sum(-1)[:, None]
        semantic_mask, acoustic_mask = self._build_masks(semantic_valid, flow_mask)
        for layer_index in range(self.config.num_hidden_layers):
            layer = partial(self._joint_attention_layer, layer_index=layer_index)
            run_layer = partial(checkpoint, layer, use_reentrant=False) if self.gradient_checkpointing and self.training else layer
            semantic, acoustic = run_layer(
                semantic,
                acoustic,
                semantic_position_ids,
                acoustic_position_ids,
                semantic_mask,
                acoustic_mask,
            )
        semantic = self.semantic_branch.norm(semantic)
        acoustic = self.acoustic_branch.norm(acoustic)
        token_hidden = semantic[:, prefix_len:]
        semantic_logits = self.semantic_head(token_hidden)
        flow_velocity = self.flow_out(acoustic)
        flow_velocity = flow_velocity.masked_fill(~flow_mask[..., None], 0)
        if semantic_labels is not None:
            semantic_labels = semantic_labels.to(self.device).clone()
            semantic_labels.masked_fill_(~semantic_valid[:, prefix_len:], IGNORE_INDEX)
            semantic_labels[:, 1:].masked_fill_(~semantic_valid[:, prefix_len:-1], IGNORE_INDEX)
        ntp_loss, flow_loss, total = self._losses(
            semantic_logits,
            semantic_labels,
            flow_velocity,
            target_velocity,
            flow_mask,
        )
        return MoTTransfusionOutput(
            semantic_logits=semantic_logits,
            flow_velocity=flow_velocity,
            ntp_loss=ntp_loss,
            flow_loss=flow_loss,
            loss=total,
            semantic_hidden=token_hidden,
            acoustic_hidden=acoustic,
            flow_time=flow_time,
        )

    @torch.no_grad()
    def sample_flow(
        self,
        *,
        semantic_input_ids: torch.LongTensor,
        num_frames: int,
        steps: int = 16,
        condition_embeds: Optional[torch.Tensor] = None,
        semantic_attention_mask: Optional[torch.Tensor] = None,
        condition_mask: Optional[torch.Tensor] = None,
        flow_attention_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        noisy_flow_condition: Optional[torch.Tensor] = None,
        flow_source: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Midpoint integration from Gaussian noise or the degraded-mel bridge source."""
        if steps < 1 or num_frames < 1:
            raise ValueError("num_frames and steps must be positive")
        if self.training:
            raise ValueError("Call eval() before flow sampling")
        batch = semantic_input_ids.shape[0]
        if self.config.flow_mode == "noisy_bridge":
            if noisy_flow_condition is not None:
                raise ValueError("Bridge sampling has no additive mel condition")
            if flow_source is None or flow_source.shape != (batch, num_frames, self.config.flow_dim):
                raise ValueError("Bridge sampling requires degraded mel as its initial flow_source")
            state = flow_source.to(device=self.device, dtype=torch.float32).clone()
        else:
            if flow_source is not None:
                raise ValueError("Gaussian sampling starts from noise, not flow_source")
            state = torch.randn(batch, num_frames, self.config.flow_dim, device=self.device,
                                dtype=torch.float32, generator=generator)
        dt = 1.0 / steps
        for step in range(steps):
            t = torch.full((batch,), step * dt, device=self.device, dtype=torch.float32)
            first = self(
                semantic_input_ids=semantic_input_ids,
                flow_state=state,
                flow_time=t,
                condition_embeds=condition_embeds,
                semantic_attention_mask=semantic_attention_mask,
                condition_mask=condition_mask,
                flow_attention_mask=flow_attention_mask,
                noisy_flow_condition=noisy_flow_condition,
            ).flow_velocity
            midpoint = state + 0.5 * dt * first
            second = self(
                semantic_input_ids=semantic_input_ids,
                flow_state=midpoint,
                flow_time=t + 0.5 * dt,
                condition_embeds=condition_embeds,
                semantic_attention_mask=semantic_attention_mask,
                condition_mask=condition_mask,
                flow_attention_mask=flow_attention_mask,
                noisy_flow_condition=noisy_flow_condition,
            ).flow_velocity
            state = state + dt * second
        return state.float()


__all__ = [
    "IGNORE_INDEX",
    "MoTTransfusionConfig",
    "MoTTransfusion",
    "MoTTransfusionOutput",
    "Qwen3Branch",
]
