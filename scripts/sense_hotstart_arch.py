"""Hot-start CFM architecture.

This module intentionally leaves SenSE's original CFM/DiT untouched.  The
variant starts the flow at the degraded Mel and therefore does not carry a
second ``cond_noisy`` input branch.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from random import random
from torch.nn.utils.rnn import pad_sequence
from torchdiffeq import odeint

from sense.model.backbones.dit import DiT, TextEmbedding
from sense.model.cfm import CFM
from sense.model.modules import ConvPositionEmbedding
from sense.model.utils import lens_to_mask, mask_from_frac_lengths


class HotStartInputEmbedding(nn.Module):
    def __init__(self, mel_dim, text_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(mel_dim * 2 + text_dim, out_dim)
        self.conv_pos_embed = ConvPositionEmbedding(dim=out_dim)

    def forward(self, x, cond, text_embed, drop_audio_cond=False):
        if drop_audio_cond:
            cond = torch.zeros_like(cond)
        x = self.proj(torch.cat((x, cond, text_embed), dim=-1))
        return self.conv_pos_embed(x) + x


class HotStartDiT(DiT):
    """DiT with input ``[x_t, clean_cond, text]`` (no noisy-cond branch)."""

    def __init__(self, *, mel_dim=100, text_dim=None, **kwargs):
        super().__init__(mel_dim=mel_dim, text_dim=text_dim, **kwargs)
        text_dim = mel_dim if text_dim is None else text_dim
        self.input_embed = HotStartInputEmbedding(mel_dim, text_dim, self.dim)

    def forward(self, x, cond, text, time, drop_audio_cond, drop_text,
                mask=None, cache=False):
        batch, seq_len = x.shape[:2]
        if time.ndim == 0:
            time = time.repeat(batch)
        t = self.time_embed(time)
        if cache:
            key = "text_uncond" if drop_text else "text_cond"
            cached = getattr(self, key)
            if cached is None:
                cached = self.text_embed(text, seq_len, drop_text=drop_text)
                setattr(self, key, cached)
            text_embed = cached
        else:
            text_embed = self.text_embed(text, seq_len, drop_text=drop_text)
        x = self.input_embed(x, cond, text_embed, drop_audio_cond=drop_audio_cond)
        rope = self.rotary_embed.forward_from_seq_len(seq_len)
        if self.long_skip_connection is not None:
            residual = x
        for block in self.transformer_blocks:
            if self.checkpoint_activations:
                x = torch.utils.checkpoint.checkpoint(
                    self.ckpt_wrapper(block), x, t, mask, rope, use_reentrant=False
                )
            else:
                x = block(x, t, mask=mask, rope=rope)
        if self.long_skip_connection is not None:
            x = self.long_skip_connection(torch.cat((x, residual), dim=-1))
        return self.proj_out(self.norm_out(x, t))


class HotStartCFM(CFM):
    """CFM whose source endpoint is the paired noisy Mel."""

    def forward(self, inp, noisy_inp, text, *, lens=None, noise_scheduler=None):
        if inp.ndim == 2:
            inp = self.mel_spec(inp).permute(0, 2, 1)
        if noisy_inp.ndim == 2:
            noisy_inp = self.mel_spec(noisy_inp).permute(0, 2, 1)
        batch, seq_len = inp.shape[:2]
        if lens is None:
            lens = torch.full((batch,), seq_len, device=self.device, dtype=torch.long)
        mask = lens_to_mask(lens, length=seq_len)
        time = torch.rand((batch,), dtype=inp.dtype, device=self.device)
        x0, x1 = noisy_inp, inp
        t = time[:, None, None]
        xt = (1 - t) * x0 + t * x1
        flow = x1 - x0
        drop_audio_cond = random() < self.audio_drop_prob
        drop_text = random() < self.text_drop_prob
        if random() < self.cond_drop_prob:
            drop_audio_cond, drop_text = True, True
        # Noisy Mel is the state, not a second condition.  Clean condition is
        # intentionally absent in this restoration configuration.
        cond = torch.zeros_like(x1)
        pred = self.transformer(
            x=xt, cond=cond, text=text, time=time, mask=mask,
            drop_audio_cond=drop_audio_cond, drop_text=drop_text,
        )
        loss = F.mse_loss(pred, flow, reduction="none")[mask]
        return loss.mean(), cond, pred

    @torch.no_grad()
    def sample(self, noisy_inp, text, duration=None, *, lens=None, steps=32,
               cfg_strength=1.0, seed=None, vocoder=None, no_token=False):
        """Integrate from the supplied noisy Mel to the clean Mel endpoint."""
        self.eval()
        if noisy_inp.ndim == 2:
            noisy_inp = self.mel_spec(noisy_inp).permute(0, 2, 1)
        noisy_inp = noisy_inp.to(next(self.parameters()).dtype)
        batch, seq_len = noisy_inp.shape[:2]
        if duration is None:
            duration = torch.full((batch,), seq_len, device=noisy_inp.device, dtype=torch.long)
        elif isinstance(duration, int):
            duration = torch.full((batch,), duration, device=noisy_inp.device, dtype=torch.long)
        duration = duration.clamp(max=seq_len)
        max_duration = int(duration.amax())
        noisy = F.pad(noisy_inp, (0, 0, 0, max_duration - seq_len))
        cond = torch.zeros_like(noisy)
        mask = lens_to_mask(duration, length=max_duration) if batch > 1 else None

        def fn(t, x):
            pred = self.transformer(x=x, cond=cond, text=text, time=t, mask=mask,
                                    drop_audio_cond=False, drop_text=no_token, cache=True)
            if cfg_strength <= 1e-5:
                return pred
            null = self.transformer(x=x, cond=cond, text=text, time=t, mask=mask,
                                    drop_audio_cond=True, drop_text=True, cache=True)
            return pred + (pred - null) * cfg_strength

        if seed is not None:
            torch.manual_seed(seed)
        # The source endpoint is the observed noisy Mel itself.
        y0 = noisy
        t = torch.linspace(0, 1, steps + 1, device=noisy.device, dtype=noisy.dtype)
        trajectory = odeint(fn, y0, t, **self.odeint_kwargs)
        self.transformer.clear_cache()
        out = trajectory[-1]
        if vocoder is not None:
            out = vocoder(out.permute(0, 2, 1))
        return out, trajectory


class LegacyInputHotStartCFM(CFM):
    """Cold-start bridge with the original CFM/DiT input architecture.

    The noisy Mel is used as the flow source ``x0``.  The legacy
    ``cond_noisy`` input is kept at zero, so the original 3-Mel-channel
    projection and checkpoint shapes remain unchanged.
    """

    def forward(self, inp, noisy_inp, text, *, lens=None, noise_scheduler=None):
        if inp.ndim == 2:
            inp = self.mel_spec(inp).permute(0, 2, 1)
        if noisy_inp.ndim == 2:
            noisy_inp = self.mel_spec(noisy_inp).permute(0, 2, 1)
        batch, seq_len = inp.shape[:2]
        if lens is None:
            lens = torch.full((batch,), seq_len, device=self.device, dtype=torch.long)
        mask = lens_to_mask(lens, length=seq_len)
        frac_lengths = torch.zeros((batch,), device=self.device).uniform_(*self.frac_lengths_mask)
        rand_span_mask = mask_from_frac_lengths(lens, frac_lengths)
        if rand_span_mask.shape[-1] < seq_len:
            rand_span_mask = F.pad(rand_span_mask, (0, seq_len - rand_span_mask.shape[-1]), value=False)
        rand_span_mask &= mask

        x1 = inp
        x0 = noisy_inp
        time = torch.rand((batch,), dtype=inp.dtype, device=self.device)
        t = time[:, None, None]
        phi = (1 - t) * x0 + t * x1
        flow = x1 - x0
        cond = torch.where(rand_span_mask[..., None], torch.zeros_like(x1), x1)
        cond = torch.where(mask[..., None], cond, torch.zeros_like(cond))
        # Preserve the original noisy-condition branch shape, but remove its
        # information entirely for this ablation.
        cond_noisy = torch.zeros_like(noisy_inp)
        drop_audio_cond = random() < self.audio_drop_prob
        if random() < self.cond_drop_prob:
            drop_audio_cond, drop_noisy_audio_cond, drop_text = True, True, True
        else:
            drop_noisy_audio_cond, drop_text = False, False
        pred = self.transformer(
            x=phi, cond=cond, cond_noisy=cond_noisy, text=text, time=time,
            mask=mask, drop_audio_cond=drop_audio_cond,
            drop_noisy_audio_cond=drop_noisy_audio_cond, drop_text=drop_text,
        )
        loss = F.mse_loss(pred, flow, reduction="none")[rand_span_mask]
        return loss.mean(), cond, pred

    @torch.no_grad()
    def sample(self, noisy_inp, text, duration=None, *, lens=None, steps=32,
               cfg_strength=1.0, seed=None, vocoder=None, no_token=False, **kwargs):
        """Integrate from noisy Mel while keeping the legacy noisy branch zero."""
        self.eval()
        if noisy_inp.ndim == 2:
            noisy_inp = self.mel_spec(noisy_inp).permute(0, 2, 1)
        noisy_inp = noisy_inp.to(next(self.parameters()).dtype)
        batch, seq_len = noisy_inp.shape[:2]
        if duration is None:
            duration = torch.full((batch,), seq_len, device=noisy_inp.device, dtype=torch.long)
        elif isinstance(duration, int):
            duration = torch.full((batch,), duration, device=noisy_inp.device, dtype=torch.long)
        duration = duration.clamp(max=seq_len)
        max_duration = int(duration.amax())
        noisy = F.pad(noisy_inp, (0, 0, 0, max_duration - seq_len))
        cond = torch.zeros_like(noisy)
        cond_noisy = torch.zeros_like(noisy)
        mask = lens_to_mask(duration, length=max_duration) if batch > 1 else None

        def fn(t, x):
            pred = self.transformer(
                x=x, cond=cond, cond_noisy=cond_noisy, text=text, time=t,
                mask=mask, drop_audio_cond=False, drop_noisy_audio_cond=False,
                drop_text=no_token, cache=True,
            )
            if cfg_strength <= 1e-5:
                return pred
            null = self.transformer(
                x=x, cond=cond, cond_noisy=cond_noisy, text=text, time=t,
                mask=mask, drop_audio_cond=True, drop_noisy_audio_cond=True,
                drop_text=True, cache=True,
            )
            return pred + (pred - null) * cfg_strength

        if seed is not None:
            torch.manual_seed(seed)
        t = torch.linspace(0, 1, steps + 1, device=noisy.device, dtype=noisy.dtype)
        trajectory = odeint(fn, noisy, t, **self.odeint_kwargs)
        self.transformer.clear_cache()
        out = trajectory[-1]
        if vocoder is not None:
            out = vocoder(out.permute(0, 2, 1))
        return out, trajectory


def load_hotstart_checkpoint(model, path):
    """Load compatible weights; skip only the changed input projection."""
    from safetensors.torch import load_file
    state = load_file(str(path), device="cpu")
    own = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    # Migrate the old [x, clean_cond, noisy_cond, text] projection into the
    # new [x, clean_cond, text] projection instead of losing the whole layer.
    old_key = "transformer.input_embed.proj.weight"
    new_key = old_key
    if old_key in state and new_key in own and state[old_key].ndim == 2:
        old_w, new_w = state[old_key], own[new_key].clone()
        mel_dim = model.num_channels
        text_dim = old_w.shape[1] - 3 * mel_dim
        if new_w.shape[1] == 2 * mel_dim + text_dim:
            new_w[:, :mel_dim] = old_w[:, :mel_dim]
            new_w[:, mel_dim:2 * mel_dim] = old_w[:, mel_dim:2 * mel_dim]
            new_w[:, 2 * mel_dim:] = old_w[:, 3 * mel_dim:]
            compatible[new_key] = new_w
    result = model.load_state_dict(compatible, strict=False)
    skipped = sorted(set(state) - set(compatible))
    return result, skipped
