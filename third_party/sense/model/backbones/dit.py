"""
ein notation:
b - batch
n - sequence
nt - text sequence
nw - raw wave length
d - dimension
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from x_transformers.x_transformers import RotaryEmbedding

from sense.model.modules import (
    AdaLayerNorm_Final,
    ConvNeXtV2Block,
    ConvPositionEmbedding,
    DiTBlock,
    TimestepEmbedding,
    get_pos_embed_indices,
    precompute_freqs_cis,
)


# Text embedding


class TextEmbedding(nn.Module):
    def __init__(
        self,
        text_num_embeds,
        text_dim,
        mask_padding=True,
        conv_layers=0,
        conv_mult=2,
        text_alignment="prefix_pad",
        text_token_rate=None,
        mel_frame_rate=None,
    ):
        super().__init__()
        self.text_embed = nn.Embedding(text_num_embeds + 1, text_dim)  # use 0 as filler token

        self.mask_padding = mask_padding  # mask filler and batch padding tokens or not
        self.text_alignment = text_alignment
        if text_alignment not in ("prefix_pad", "rate_matched"):
            raise ValueError(
                f"Unknown text_alignment={text_alignment!r}; expected "
                "'prefix_pad' or 'rate_matched'"
            )
        if text_alignment == "rate_matched":
            if text_token_rate is None or mel_frame_rate is None:
                raise ValueError(
                    "rate_matched text alignment requires text_token_rate and "
                    "mel_frame_rate"
                )
            if text_token_rate <= 0 or mel_frame_rate <= 0:
                raise ValueError("text and Mel rates must be positive")
            self.text_to_mel_ratio = float(mel_frame_rate) / float(text_token_rate)
        else:
            self.text_to_mel_ratio = None

        if conv_layers > 0:
            self.extra_modeling = True
            self.precompute_max_pos = 4096  # ~44s of 24khz audio
            self.register_buffer("freqs_cis", precompute_freqs_cis(text_dim, self.precompute_max_pos), persistent=False)
            self.text_blocks = nn.Sequential(
                *[ConvNeXtV2Block(text_dim, text_dim * conv_mult) for _ in range(conv_layers)]
            )
        else:
            self.extra_modeling = False

    def forward(self, text: int["b nt"], seq_len, drop_text=False):  # noqa: F722
        already_embedded = False
        if self.text_alignment == "prefix_pad":
            # Historical SenSE behavior: token embeddings occupy the prefix of
            # the Mel sequence and the remaining positions are zero padded.
            text = text + 1  # use 0 as filler token. preprocess of batch pad -1, see list_str_to_idx()
            text = text[:, :seq_len]  # curtail if character tokens are more than the mel spec tokens
            batch, text_len = text.shape[0], text.shape[1]
            text = F.pad(text, (0, seq_len - text_len), value=0)
            if self.mask_padding:
                text_mask = text == 0
        else:
            # Rate-matched path for speech tokens.  Interpolation is performed
            # on continuous embeddings, never on discrete token IDs.  Valid
            # token spans are expanded to their expected Mel-frame duration;
            # only then is the remainder padded and masked.
            raw_text = text
            valid = raw_text >= 0
            token_lengths = valid.sum(dim=-1)
            safe_text = raw_text.clamp_min(-1) + 1
            token_hidden = self.text_embed(safe_text)
            already_embedded = True
            batch = raw_text.shape[0]
            text = token_hidden.new_zeros((batch, seq_len, token_hidden.shape[-1]))
            target_lengths = torch.round(token_lengths.float() * self.text_to_mel_ratio)
            target_lengths = target_lengths.to(dtype=torch.long).clamp_(min=1, max=seq_len)
            for row in range(batch):
                source_len = int(token_lengths[row].item())
                if source_len == 0:
                    target_lengths[row] = 0
                    continue
                target_len = int(target_lengths[row].item())
                source = token_hidden[row, :source_len].transpose(0, 1).unsqueeze(0)
                if source_len == 1:
                    expanded = source.expand(-1, -1, target_len)
                else:
                    expanded = F.interpolate(source, size=target_len, mode="linear", align_corners=False)
                text[row, :target_len] = expanded.squeeze(0).transpose(0, 1)
            if self.mask_padding:
                positions = torch.arange(seq_len, device=text.device).unsqueeze(0)
                text_mask = positions >= target_lengths.to(text.device).unsqueeze(1)

        if drop_text:  # cfg for text
            text = torch.zeros_like(text)

        if not already_embedded:
            text = self.text_embed(text)  # b n -> b n d

        # possible extra modeling
        if self.extra_modeling:
            # sinus pos emb
            batch_start = torch.zeros((batch,), dtype=torch.long, device=text.device)
            pos_idx = get_pos_embed_indices(batch_start, seq_len, max_pos=self.precompute_max_pos)
            text_pos_embed = self.freqs_cis[pos_idx]
            text = text + text_pos_embed

            # convnextv2 blocks
            if self.mask_padding:
                text = text.masked_fill(text_mask.unsqueeze(-1).expand(-1, -1, text.size(-1)), 0.0)
                for block in self.text_blocks:
                    text = block(text)
                    text = text.masked_fill(text_mask.unsqueeze(-1).expand(-1, -1, text.size(-1)), 0.0)
            else:
                text = self.text_blocks(text)

        return text

    def forward_embedded(
        self,
        text: torch.Tensor,
        seq_len: int,
        text_mask: torch.BoolTensor | None = None,
        drop_text: bool = False,
    ):
        """Apply the original text post-processing to continuous embeddings.

        SenSE's discrete path first looks up the token embedding and then,
        when ``conv_layers`` is enabled, applies the same positional table and
        ConvNeXt text blocks.  Continuous semantic latents must enter at that
        exact point; bypassing these blocks changes the CFM architecture.  The
        caller supplies the valid prefix mask because zero is a valid value for
        a continuous embedding and cannot be used to infer padding.
        """
        if text.ndim != 3:
            raise ValueError(f"continuous text embedding must be [B, N, D], got {tuple(text.shape)}")
        batch, width, dim = text.shape
        if dim != self.text_embed.embedding_dim:
            raise ValueError(
                f"continuous text dimension {dim} does not match {self.text_embed.embedding_dim}"
            )
        if width < seq_len:
            text = F.pad(text, (0, 0, 0, seq_len - width))
        else:
            text = text[:, :seq_len]
        if text_mask is None:
            text_mask = torch.ones((batch, seq_len), dtype=torch.bool, device=text.device)
        else:
            text_mask = text_mask.to(device=text.device, dtype=torch.bool)
            if text_mask.shape[0] != batch:
                raise ValueError("continuous text mask batch size does not match text embeddings")
            if text_mask.shape[1] < seq_len:
                text_mask = F.pad(text_mask, (0, seq_len - text_mask.shape[1]))
            else:
                text_mask = text_mask[:, :seq_len]

        if drop_text:
            text = torch.zeros_like(text)
        if not self.extra_modeling:
            return text

        batch_start = torch.zeros((batch,), dtype=torch.long, device=text.device)
        pos_idx = get_pos_embed_indices(batch_start, seq_len, max_pos=self.precompute_max_pos)
        text = text + self.freqs_cis[pos_idx]
        if self.mask_padding:
            text = text.masked_fill(~text_mask.unsqueeze(-1), 0.0)
            for block in self.text_blocks:
                text = block(text)
                text = text.masked_fill(~text_mask.unsqueeze(-1), 0.0)
        else:
            text = self.text_blocks(text)
        return text


# noised input audio and context mixing embedding


class InputEmbedding(nn.Module):
    def __init__(self, mel_dim, text_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(mel_dim * 3 + text_dim, out_dim)
        self.conv_pos_embed = ConvPositionEmbedding(dim=out_dim)

    def forward(self, x: float["b n d"], cond: float["b n d"], cond_noisy: float["b n d"], text_embed: float["b n d"], drop_audio_cond=False, drop_noisy_audio_cond=False):  # noqa: F722
        if drop_audio_cond:  # cfg for cond audio
            cond = torch.zeros_like(cond)
        if drop_noisy_audio_cond:  # cfg for cond noisy audio
            cond_noisy = torch.zeros_like(cond_noisy)

        x = self.proj(torch.cat((x, cond, cond_noisy, text_embed), dim=-1))
        x = self.conv_pos_embed(x) + x
        return x


# Transformer backbone using DiT blocks


class DiT(nn.Module):
    def __init__(
        self,
        *,
        dim,
        depth=8,
        heads=8,
        dim_head=64,
        dropout=0.1,
        ff_mult=4,
        mel_dim=100,
        text_num_embeds=256,
        text_dim=None,
        text_mask_padding=True,
        qk_norm=None,
        conv_layers=0,
        text_alignment="prefix_pad",
        text_token_rate=None,
        mel_frame_rate=None,
        pe_attn_head=None,
        long_skip_connection=False,
        checkpoint_activations=False,
    ):
        super().__init__()

        self.time_embed = TimestepEmbedding(dim)
        if text_dim is None:
            text_dim = mel_dim
        self.text_embed = TextEmbedding(
            text_num_embeds,
            text_dim,
            mask_padding=text_mask_padding,
            conv_layers=conv_layers,
            text_alignment=text_alignment,
            text_token_rate=text_token_rate,
            mel_frame_rate=mel_frame_rate,
        )
        self.text_cond, self.text_uncond = None, None  # text cache
        self.input_embed = InputEmbedding(mel_dim, text_dim, dim)

        self.rotary_embed = RotaryEmbedding(dim_head)

        self.dim = dim
        self.depth = depth

        self.transformer_blocks = nn.ModuleList(
            [
                DiTBlock(
                    dim=dim,
                    heads=heads,
                    dim_head=dim_head,
                    ff_mult=ff_mult,
                    dropout=dropout,
                    qk_norm=qk_norm,
                    pe_attn_head=pe_attn_head,
                )
                for _ in range(depth)
            ]
        )
        self.long_skip_connection = nn.Linear(dim * 2, dim, bias=False) if long_skip_connection else None

        self.norm_out = AdaLayerNorm_Final(dim)  # final modulation
        self.proj_out = nn.Linear(dim, mel_dim)

        self.checkpoint_activations = checkpoint_activations

        self.initialize_weights()

    def initialize_weights(self):
        # Zero-out AdaLN layers in DiT blocks:
        for block in self.transformer_blocks:
            nn.init.constant_(block.attn_norm.linear.weight, 0)
            nn.init.constant_(block.attn_norm.linear.bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.norm_out.linear.weight, 0)
        nn.init.constant_(self.norm_out.linear.bias, 0)
        nn.init.constant_(self.proj_out.weight, 0)
        nn.init.constant_(self.proj_out.bias, 0)

    def ckpt_wrapper(self, module):
        # https://github.com/chuanyangjin/fast-DiT/blob/main/models.py
        def ckpt_forward(*inputs):
            outputs = module(*inputs)
            return outputs

        return ckpt_forward

    def clear_cache(self):
        self.text_cond, self.text_uncond = None, None

    def forward(
        self,
        x: float["b n d"],  # nosied input audio  # noqa: F722
        cond: float["b n d"],  # masked cond audio  # noqa: F722
        cond_noisy: float["b n d"],  # masked cond noisy audio  # noqa: F722
        text: int["b nt"],  # text  # noqa: F722
        time: float["b"] | float[""],  # time step  # noqa: F821 F722
        drop_audio_cond,  # cfg for cond audio
        drop_noisy_audio_cond,  # cfg for cond noisy audio
        drop_text,  # cfg for text
        mask: bool["b n"] | None = None,  # noqa: F722
        cache=False,
    ):
        batch, seq_len = x.shape[0], x.shape[1]
        if time.ndim == 0:
            time = time.repeat(batch)

        # t: conditioning time, text: text, x: noised audio + cond audio + text
        t = self.time_embed(time)
        if cache:
            if drop_text:
                if self.text_uncond is None:
                    self.text_uncond = self.text_embed(text, seq_len, drop_text=True)
                text_embed = self.text_uncond
            else:
                if self.text_cond is None:
                    self.text_cond = self.text_embed(text, seq_len, drop_text=False)
                text_embed = self.text_cond
        else:
            text_embed = self.text_embed(text, seq_len, drop_text=drop_text)
        x = self.input_embed(x, cond, cond_noisy, text_embed, drop_audio_cond=drop_audio_cond, drop_noisy_audio_cond=drop_noisy_audio_cond)

        rope = self.rotary_embed.forward_from_seq_len(seq_len)

        if self.long_skip_connection is not None:
            residual = x

        for block in self.transformer_blocks:
            if self.checkpoint_activations:
                # https://pytorch.org/docs/stable/checkpoint.html#torch.utils.checkpoint.checkpoint
                x = torch.utils.checkpoint.checkpoint(self.ckpt_wrapper(block), x, t, mask, rope, use_reentrant=False)
            else:
                x = block(x, t, mask=mask, rope=rope)

        if self.long_skip_connection is not None:
            x = self.long_skip_connection(torch.cat((x, residual), dim=-1))

        x = self.norm_out(x, t)
        output = self.proj_out(x)

        return output

    def forward_with_text_embedding(
        self,
        x: float["b n d"],
        cond: float["b n d"],
        cond_noisy: float["b n d"],
        text_embed: float["b n text_dim"],
        time: float["b"] | float[""],  # noqa: F821 F722
        *,
        text_mask: bool["b n"] | None = None,  # noqa: F722
        drop_audio_cond: bool = False,
        drop_noisy_audio_cond: bool = False,
        mask: bool["b n"] | None = None,  # noqa: F722
    ):
        """Run the original DiT with a precomputed continuous text stream.

        The CFM input layout and timestep path are deliberately identical to
        :meth:`forward`.  Only the discrete ``text -> Embedding`` operation is
        replaced by a caller-provided ``[B, N, text_dim]`` tensor.  This is the
        insertion point used by the continuous-latent CFM variant.
        """
        batch, seq_len = x.shape[0], x.shape[1]
        if time.ndim == 0:
            time = time.repeat(batch)
        if text_embed.shape[:2] != (batch, seq_len):
            raise ValueError(
                f"text_embed must have shape [B={batch}, N={seq_len}, D], "
                f"got {tuple(text_embed.shape)}"
            )
        if text_embed.shape[-1] != self.text_embed.text_embed.embedding_dim:
            raise ValueError(
                f"text_embed dimension {text_embed.shape[-1]} does not match "
                f"DiT text_dim {self.text_embed.text_embed.embedding_dim}"
            )

        t = self.time_embed(time)
        text_embed = self.text_embed.forward_embedded(text_embed, seq_len, text_mask=text_mask)
        x = self.input_embed(
            x,
            cond,
            cond_noisy,
            text_embed,
            drop_audio_cond=drop_audio_cond,
            drop_noisy_audio_cond=drop_noisy_audio_cond,
        )
        rope = self.rotary_embed.forward_from_seq_len(seq_len)

        residual = x if self.long_skip_connection is not None else None
        for block in self.transformer_blocks:
            if self.checkpoint_activations:
                x = torch.utils.checkpoint.checkpoint(
                    self.ckpt_wrapper(block), x, t, mask, rope, use_reentrant=False
                )
            else:
                x = block(x, t, mask=mask, rope=rope)

        if residual is not None:
            x = self.long_skip_connection(torch.cat((x, residual), dim=-1))
        x = self.norm_out(x, t)
        return self.proj_out(x)
