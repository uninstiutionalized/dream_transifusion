from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from enhance_dream.condition_encoder import FusionConditionEncoder
from enhance_dream.diffusion_mask import sample_token_mask


@dataclass
class NativePackedBatch:
    inputs_embeds: torch.Tensor
    attention_mask: torch.BoolTensor
    position_ids: torch.LongTensor
    labels: torch.LongTensor
    target_mask: torch.BoolTensor
    target_offset: int


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def apply_rope(x: torch.Tensor, position_ids: torch.LongTensor, theta: float) -> torch.Tensor:
    # x: [B, H, L, D]
    dim = x.shape[-1]
    inv = theta ** (-torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim)
    angles = position_ids.float().unsqueeze(-1) * inv
    cos, sin = angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)
    even, odd = x.float()[..., 0::2], x.float()[..., 1::2]
    out = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    return out.to(x.dtype)


class NativeAttention(nn.Module):
    def __init__(self, hidden_size: int, heads: int, kv_heads: int, rope_theta: float, dropout: float):
        super().__init__()
        if hidden_size % heads or heads % kv_heads:
            raise ValueError("hidden_size must divide heads and heads must divide kv_heads")
        self.heads, self.kv_heads = heads, kv_heads
        self.head_dim = hidden_size // heads
        self.rope_theta, self.dropout = rope_theta, dropout
        self.q_proj = nn.Linear(hidden_size, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, position_ids: torch.LongTensor, attention_mask: torch.BoolTensor) -> torch.Tensor:
        b, length, _ = x.shape
        shape = lambda value, count: value.view(b, length, count, self.head_dim).transpose(1, 2)
        q = apply_rope(shape(self.q_proj(x), self.heads), position_ids, self.rope_theta)
        k = apply_rope(shape(self.k_proj(x), self.kv_heads), position_ids, self.rope_theta)
        v = shape(self.v_proj(x), self.kv_heads)
        if self.kv_heads != self.heads:
            repeats = self.heads // self.kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        # Bidirectional DLM attention. Invalid positions are blocked as keys; inputs are normally unpadded.
        # CANN 8.2 does not accept CUDA's broadcast-only ``[B,1,1,S]`` mask.
        # Do not materialize the much larger ``[B,1,S,S]`` workaround: it can
        # add several GiB at the 10-second training shape.  TND FlashAttention
        # removes padded rows and uses segment endpoints to keep examples
        # independent, preserving the same bidirectional attention semantics.
        if (x.device.type == "npu" and x.dtype in (torch.bfloat16, torch.float16)):
            from enhance_joint_cfm.layers import PackedAttentionPlan, packed_attention
            plan = PackedAttentionPlan.from_masks(attention_mask, attention_mask, causal=False)
            out = packed_attention(q, k, v, plan=plan)
        else:
            mask = attention_mask[:, None, None, :]
            if x.device.type == "npu":
                # Legacy standalone checkpoints are evaluated in FP32. The
                # NPU SDPA route still calls FlashAttentionScore, whose mask
                # cannot broadcast the query dimension. Keep FP32 and the
                # exact key-padding semantics; BF16 training above uses TND.
                mask = mask.expand(b, 1, length, length).contiguous()
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0, is_causal=False
            )
        return self.o_proj(out.transpose(1, 2).reshape(b, length, -1))


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class NativeBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, heads: int, kv_heads: int, rope_theta: float, dropout: float):
        super().__init__()
        self.input_norm = RMSNorm(hidden_size)
        self.attn = NativeAttention(hidden_size, heads, kv_heads, rope_theta, dropout)
        self.post_norm = RMSNorm(hidden_size)
        self.mlp = SwiGLU(hidden_size, intermediate_size)

    def forward(self, x, position_ids, attention_mask):
        x = x + self.attn(self.input_norm(x), position_ids, attention_mask)
        return x + self.mlp(self.post_norm(x))


class NativeBackbone(nn.Module):
    def __init__(self, layers: int, hidden_size: int, intermediate_size: int, heads: int, kv_heads: int, rope_theta: float, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList([
            NativeBlock(hidden_size, intermediate_size, heads, kv_heads, rope_theta, dropout)
            for _ in range(layers)
        ])
        self.norm = RMSNorm(hidden_size)
        self.gradient_checkpointing = False

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing = True

    def forward(self, x, position_ids, attention_mask):
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, position_ids, attention_mask, use_reentrant=False)
            else:
                x = layer(x, position_ids, attention_mask)
        return self.norm(x)


class NativeAudioDLM(nn.Module):
    """Randomly initialized audio-token-only bidirectional diffusion language model."""
    is_audio_only = True

    def __init__(self, *, wavlm_path: str, wavlm_sample_rate: int, audio_codebook_size: int,
                 condition_mode: str, semantic_backbone: str, fusion_mode: str, condition_time_mode: str,
                 condition_rate_hz: float, fusion_hidden_size: int, fusion_num_layers: int,
                 fusion_num_heads: int, fusion_ffn_size: int, condition_dropout: float, sample_rate: int,
                 mel_n_fft: int, mel_hop_length: int, mel_n_mels: int, torch_dtype: torch.dtype,
                 wavlm_layer_weighting: bool = False, wavlm_layer_weighting_init: str = "uniform",
                 whisper_path: str | None = None, whisper_sample_rate: int = 16000,
                 whisper_layer_weighting: bool = False, whisper_layer_weighting_init: str = "uniform",
                 hidden_size: int = 768, num_layers: int = 12, num_attention_heads: int = 12,
                 num_key_value_heads: int = 4, intermediate_size: int = 3200,
                 rope_theta: float = 1_000_000.0, attention_dropout: float = 0.0):
        super().__init__()
        self.audio_codebook_size = audio_codebook_size
        self.mask_token_id = audio_codebook_size
        self.bos_token_id = audio_codebook_size + 1
        self.eos_token_id = audio_codebook_size + 2
        self.cond_start_token_id = audio_codebook_size + 3
        self.cond_end_token_id = audio_codebook_size + 4
        self.vocab_size = audio_codebook_size + 5
        self.hidden_size = hidden_size
        self.model = NativeBackbone(num_layers, hidden_size, intermediate_size, num_attention_heads,
                                    num_key_value_heads, rope_theta, attention_dropout)
        self.audio_input_embeddings = nn.Embedding(self.vocab_size, hidden_size)
        self.audio_output_head = nn.Linear(hidden_size, audio_codebook_size, bias=False)
        self.model.apply(self._init_weights)
        self.audio_input_embeddings.apply(self._init_weights)
        self.audio_output_head.apply(self._init_weights)
        self.condition_encoder = FusionConditionEncoder(
            hidden_size=hidden_size, condition_mode=condition_mode, semantic_backbone=semantic_backbone,
            fusion_mode=fusion_mode, condition_time_mode=condition_time_mode, condition_rate_hz=condition_rate_hz,
            fusion_hidden_size=fusion_hidden_size, fusion_num_layers=fusion_num_layers,
            fusion_num_heads=fusion_num_heads, fusion_ffn_size=fusion_ffn_size, dropout=condition_dropout,
            sample_rate=sample_rate, mel_n_fft=mel_n_fft, mel_hop_length=mel_hop_length,
            mel_n_mels=mel_n_mels, wavlm_path=wavlm_path, wavlm_sample_rate=wavlm_sample_rate,
            wavlm_layer_weighting=wavlm_layer_weighting,
            wavlm_layer_weighting_init=wavlm_layer_weighting_init,
            whisper_path=whisper_path,
            whisper_sample_rate=whisper_sample_rate,
            whisper_layer_weighting=whisper_layer_weighting,
            whisper_layer_weighting_init=whisper_layer_weighting_init,
        )
        self.model.to(dtype=torch_dtype)
        self.audio_input_embeddings.to(dtype=torch_dtype)
        self.audio_output_head.to(dtype=torch_dtype)
        self.condition_encoder.freeze_feature_extractors()

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @property
    def device(self):
        return self.audio_input_embeddings.weight.device

    def audio_codes_to_lm_ids(self, codes):
        return codes.long()

    def lm_ids_to_audio_codes(self, ids):
        if (ids < 0).any() or (ids >= self.audio_codebook_size).any():
            raise ValueError("non-audio id in generated target")
        return ids.long()

    def _embed_ids(self, ids):
        return self.audio_input_embeddings(ids.to(self.device).long())

    def encode_condition(
        self,
        source_audio,
        sample_rate: int,
        target_len: int,
        valid_lengths: torch.LongTensor | None = None,
        code_lengths: torch.LongTensor | None = None,
    ):
        embeds, _ = self._encode_condition_with_mask(
            source_audio,
            sample_rate=sample_rate,
            target_len=target_len,
            valid_lengths=valid_lengths,
            code_lengths=code_lengths,
        )
        return embeds

    def _encode_condition_with_mask(
        self,
        source_audio: torch.Tensor,
        sample_rate: int,
        target_len: int,
        valid_lengths: torch.LongTensor | None = None,
        code_lengths: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.BoolTensor | None]:
        audio = source_audio.to(self.device)
        embed_dtype = self.audio_input_embeddings.weight.dtype
        if valid_lengths is None:
            embeds = self.condition_encoder(audio, sample_rate=sample_rate, target_len=target_len)
            return embeds.to(device=self.device, dtype=embed_dtype), None

        mono = audio.mean(dim=1) if audio.dim() == 3 else audio
        lengths = valid_lengths.to(device=mono.device, dtype=torch.long)
        pieces: list[torch.Tensor] = []
        for index in range(mono.shape[0]):
            sample_target = int(code_lengths[index]) if code_lengths is not None else target_len
            piece = self.condition_encoder(
                mono[index:index + 1, :int(lengths[index])],
                sample_rate=sample_rate,
                target_len=max(1, sample_target),
            )
            pieces.append(piece)

        max_len = max(int(piece.shape[1]) for piece in pieces)
        hidden_size = int(pieces[0].shape[-1])
        embeds = pieces[0].new_zeros(mono.shape[0], max_len, hidden_size)
        mask = torch.zeros(mono.shape[0], max_len, dtype=torch.bool, device=pieces[0].device)
        for index, piece in enumerate(pieces):
            piece_len = int(piece.shape[1])
            embeds[index, :piece_len] = piece[0]
            mask[index, :piece_len] = True
        return (
            embeds.to(device=self.device, dtype=embed_dtype),
            mask.to(device=self.device),
        )

    def pack_sequence(
        self,
        condition_embeds: torch.Tensor,
        target_ids: torch.LongTensor,
        condition_mask: torch.BoolTensor | None = None,
        target_lengths: torch.LongTensor | None = None,
    ) -> NativePackedBatch:
        b, cond_len, _ = condition_embeds.shape
        special = lambda token: self._embed_ids(torch.full((b, 1), token, device=self.device, dtype=torch.long))
        pieces = [special(self.bos_token_id), special(self.cond_start_token_id), condition_embeds,
                  special(self.cond_end_token_id), self._embed_ids(target_ids), special(self.eos_token_id)]
        inputs = torch.cat(pieces, dim=1)
        target_offset = cond_len + 3
        if condition_mask is None:
            condition_mask = torch.ones((b, cond_len), dtype=torch.bool, device=self.device)
        else:
            condition_mask = condition_mask.to(device=self.device, dtype=torch.bool)
        target_len = target_ids.shape[1]
        if target_lengths is None:
            target_attention = torch.ones((b, target_len), dtype=torch.bool, device=self.device)
        else:
            target_lengths = target_lengths.to(device=self.device, dtype=torch.long)
            target_attention = (
                torch.arange(target_len, device=self.device).unsqueeze(0)
                < target_lengths.unsqueeze(1)
            )
        ones = torch.ones((b, 1), dtype=torch.bool, device=self.device)
        attention = torch.cat(
            [ones, ones, condition_mask, ones, target_attention, ones],
            dim=1,
        )
        positions = attention.long().cumsum(dim=-1) - 1
        positions.masked_fill_(~attention, 1)
        return NativePackedBatch(inputs, attention, positions,
                                 torch.full(inputs.shape[:2], -100, dtype=torch.long, device=self.device),
                                 torch.zeros(inputs.shape[:2], dtype=torch.bool, device=self.device), target_offset)

    def generation_inputs(self, condition_embeds, target_ids):
        packed = self.pack_sequence(condition_embeds, target_ids)
        return packed.inputs_embeds, packed.attention_mask, packed.position_ids, packed.target_offset

    def forward_audio_logits(self, inputs_embeds, attention_mask, position_ids):
        hidden = self.model(inputs_embeds, position_ids, attention_mask)
        return self.audio_output_head(hidden), hidden

    def pack_training_batch(self, source_audio, clean_codes, source_sample_rate, prompts=None, mask_ratio=0.5,
                            mask_pattern="mixed", span_mask_min=5, span_mask_max=50,
                            code_lengths=None, valid_lengths=None):
        del prompts
        b, length = clean_codes.shape
        if code_lengths is not None:
            code_lengths = code_lengths.to(device=self.device, dtype=torch.long)
            code_lengths = torch.clamp(code_lengths, min=1, max=length)
        condition, condition_mask = self._encode_condition_with_mask(
            source_audio,
            sample_rate=source_sample_rate,
            target_len=length,
            valid_lengths=valid_lengths,
            code_lengths=code_lengths,
        )
        mask = sample_token_mask(
            b, length, mask_ratio, mask_pattern, span_mask_min, span_mask_max,
            self.device, lengths=code_lengths,
        )
        corrupted = clean_codes.to(self.device).long().clone()
        corrupted[mask] = self.mask_token_id
        packed = self.pack_sequence(
            condition,
            corrupted,
            condition_mask=condition_mask,
            target_lengths=code_lengths,
        )
        packed.labels[:, packed.target_offset:packed.target_offset + length][mask] = clean_codes.to(self.device)[mask]
        packed.target_mask[:, packed.target_offset:packed.target_offset + length] = mask
        return packed

    def forward(self, source_audio=None, clean_codes=None, source_sample_rate=None, prompts=None, mask_ratio=0.5,
                mask_pattern="mixed", span_mask_min=5, span_mask_max=50, inputs_embeds=None,
                attention_mask=None, position_ids=None, code_lengths=None, valid_lengths=None):
        if inputs_embeds is not None:
            return self.forward_audio_logits(inputs_embeds, attention_mask, position_ids)
        packed = self.pack_training_batch(source_audio, clean_codes, source_sample_rate, prompts, mask_ratio,
                                          mask_pattern, span_mask_min, span_mask_max,
                                          code_lengths, valid_lengths)
        logits, _ = self.forward_audio_logits(torch.nan_to_num(packed.inputs_embeds), packed.attention_mask, packed.position_ids)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=50.0, neginf=-50.0)
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            packed.labels.reshape(-1),
            ignore_index=-100,
        )
        with torch.no_grad():
            per_sample_loss = torch.stack([
                F.cross_entropy(sample_logits[sample_mask].float(), sample_labels[sample_mask])
                for sample_logits, sample_labels, sample_mask in zip(
                    logits, packed.labels, packed.target_mask
                )
            ])
            selected, labels = logits[packed.target_mask].float(), packed.labels[packed.target_mask]
            pred = selected.argmax(-1)
            counts = torch.bincount(pred, minlength=self.audio_codebook_size)
            entropy = -(selected.softmax(-1) * selected.log_softmax(-1)).sum(-1).mean()
            diagnostics = {
                "token_acc": float(pred.eq(labels).float().mean().cpu()),
                "top5_acc": float(selected.topk(5, -1).indices.eq(labels[:, None]).any(-1).float().mean().cpu()),
                "prediction_mode_fraction": float((counts.max() / max(1, pred.numel())).cpu()),
                "prediction_entropy": float(entropy.cpu()), "masked_tokens": float(labels.numel()),
                "nonfinite_logits": 0.0, "sequence_length": float(logits.shape[1]),
                "per_sample_loss": per_sample_loss.detach().float().cpu().tolist(),
            }
        return loss, diagnostics
