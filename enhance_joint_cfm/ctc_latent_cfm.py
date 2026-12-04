"""Frozen 50 Hz CTC hidden states feeding the original SenSE CFM."""
from __future__ import annotations

import torch
import torchaudio.functional as AF
from torch import nn
from torch.nn import functional as F

from enhance_dream.sense_flow_decoder import _bootstrap_sense_inference_modules

_bootstrap_sense_inference_modules()
from sense.model.backbones.dit import DiT  # noqa: E402


def _valid_mask(lengths: torch.Tensor, width: int) -> torch.BoolTensor:
    return torch.arange(width, device=lengths.device)[None] < lengths[:, None]


def _conv_output_lengths(lengths: torch.Tensor, kernels, strides) -> torch.Tensor:
    """Wav2Vec2's exact floor-convolution output length."""
    result = lengths
    for kernel, stride in zip(kernels, strides):
        result = torch.div(result - int(kernel), int(stride), rounding_mode='floor') + 1
        result = result.clamp_min(0)
    return result


class CTCLatentProjector(nn.Module):
    """Map the frozen CTC last hidden state into SenSE's 512-D text stream."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CTCLatentCFM(nn.Module):
    """Original 22-layer SenSE CFM conditioned by frozen CTC hidden states.

    The CTC model is an inference-only semantic encoder.  Its final Wav2Vec2
    hidden state is approximately 50 Hz and is projected to the original SenSE
    ``text_dim=512`` insertion point.  Only the projector and the CFM DiT are
    exposed to the optimizer.
    """

    semantic_architecture = 'ctc_latent_cfm'
    semantic_fm_conditioning = 'ctc_latent'
    # The CTC encoder is frozen and contributes no semantic/FM gradient.
    # Keep the legacy resume flag explicit so generic checkpoint validation
    # can compare CTC and non-CTC architectures consistently.
    semantic_fm_grad = False
    # The Stage 1 run inherited the production prefix config.  This continuous
    # CTC path passes noisy Mel directly to the original DiT API (the legacy
    # discrete concat/prefix packing is not used), but the declared value must
    # match the saved architecture so a Stage 2 resume remains strict.
    noisy_mel_layout = 'prefix'
    use_noisy_mel = True

    def __init__(
        self,
        *,
        ctc_path: str,
        ctc_hidden_size: int = 1024,
        ctc_condition_source: str = 'noisy',
        cfm_dim: int = 1024,
        cfm_depth: int = 22,
        cfm_heads: int = 16,
        cfm_ff_mult: int = 2,
        cfm_text_dim: int = 512,
        cfm_conv_layers: int = 4,
        latent_projector_hidden_size: int = 768,
        checkpoint_activations: bool = True,
        torch_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        if ctc_condition_source not in ('noisy', 'clean'):
            raise ValueError('CTC condition source must be noisy or clean')
        self.ctc_condition_source = ctc_condition_source
        try:
            from transformers import Wav2Vec2ForCTC
        except ImportError as exc:  # pragma: no cover - image dependency guard
            raise RuntimeError('CTC latent CFM requires transformers with Wav2Vec2 support') from exc

        # Load the official CTC checkpoint locally.  The full CTC head is kept
        # for checkpoint compatibility, but only ``wav2vec2`` hidden states are
        # consumed and every CTC parameter remains frozen.
        self.semantic = Wav2Vec2ForCTC.from_pretrained(
            ctc_path, local_files_only=True, torch_dtype=torch.float32
        )
        self.semantic.requires_grad_(False)
        self.semantic.eval()
        self.ctc_hidden_size = int(ctc_hidden_size)
        self.mel_dim = 100
        self.latent_projector = CTCLatentProjector(
            self.ctc_hidden_size, latent_projector_hidden_size, cfm_text_dim
        )
        self.acoustic = DiT(
            dim=cfm_dim,
            depth=cfm_depth,
            heads=cfm_heads,
            ff_mult=cfm_ff_mult,
            mel_dim=self.mel_dim,
            text_num_embeds=1,
            text_dim=cfm_text_dim,
            text_mask_padding=True,
            conv_layers=cfm_conv_layers,
            checkpoint_activations=checkpoint_activations,
        )
        # The discrete embedding table is not used by the continuous path.
        self.acoustic.text_embed.requires_grad_(False)
        config = self.semantic.config
        self.conv_kernels = tuple(int(x) for x in config.conv_kernel)
        self.conv_strides = tuple(int(x) for x in config.conv_stride)
        self.initialization = {
            'architecture': self.semantic_architecture,
            'semantic': 'frozen_omniASR-CTC-300M-v2_last_hidden_state',
            'ctc_path': str(ctc_path),
            'ctc_rate_hz': 50.0,
            'ctc_condition_source': self.ctc_condition_source,
            'cfm': f'sense_dit_{cfm_dim}x{cfm_depth}',
            'latent_projector': f'{self.ctc_hidden_size}->{latent_projector_hidden_size}->{cfm_text_dim}',
        }

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def train(self, mode=True):
        # ``model.train()`` must never enable dropout in the frozen encoder.
        super().train(mode)
        self.semantic.eval()
        return self

    def named_branch_parameters(self):
        # The CTC encoder contributes no trainable parameters.  Its learned
        # projector is the semantic-condition adapter and receives the
        # semantic learning-rate group; the DiT is the acoustic group.
        groups = {'semantic': [], 'acoustic': []}
        for name, parameter in self.latent_projector.named_parameters():
            if parameter.requires_grad:
                groups['semantic'].append((f'latent_projector.{name}', parameter))
        for name, parameter in self.acoustic.named_parameters():
            if parameter.requires_grad:
                groups['acoustic'].append((f'acoustic.{name}', parameter))
        return groups

    @torch.no_grad()
    def encode_ctc_latent(self, batch):
        """Extract valid, normalized CTC hidden states on the accelerator."""
        source_key = 'clean_audio' if self.ctc_condition_source == 'clean' else 'source_audio'
        if source_key not in batch:
            raise ValueError(f'CTC {self.ctc_condition_source} condition requires {source_key}; '
                             'provide aligned clean/noisy audio explicitly')
        source = batch[source_key].to(self.device, dtype=torch.float32)
        wave_lengths = torch.as_tensor(batch['wave_lengths'], device=self.device, dtype=torch.long)
        if source.ndim != 2:
            raise ValueError(f'CTC source audio must be [B,T], got {tuple(source.shape)}')
        if self.device.type == 'npu':
            from enhance_dream.npu_spectral import get_npu_resampler
            source16 = get_npu_resampler(24000, 16000, self.device)(source)
        else:
            source16 = AF.resample(source, 24000, 16000)
        ctc_lengths = torch.div(wave_lengths * 16000 + 23999, 24000, rounding_mode='floor')
        ctc_lengths = ctc_lengths.clamp_min(1).clamp_max(source16.shape[-1])
        input_mask = _valid_mask(ctc_lengths, source16.shape[-1])
        mask_float = input_mask.to(source16.dtype)
        denom = ctc_lengths.to(source16.dtype).clamp_min(1)
        mean = (source16 * mask_float).sum(-1) / denom
        centered = source16 - mean[:, None]
        variance = (centered.square() * mask_float).sum(-1) / denom
        source16 = centered / variance.clamp_min(1e-7).sqrt()[:, None]
        source16 = source16.masked_fill(~input_mask, 0.0)
        with torch.autocast(device_type=self.device.type, enabled=False):
            output = self.semantic.wav2vec2(
                input_values=source16,
                attention_mask=input_mask.to(torch.long),
                output_hidden_states=False,
                return_dict=True,
            )
            hidden = output.last_hidden_state.float()
        latent_lengths = _conv_output_lengths(ctc_lengths, self.conv_kernels, self.conv_strides)
        latent_lengths = latent_lengths.clamp_max(hidden.shape[1])
        hidden = hidden.masked_fill(~_valid_mask(latent_lengths, hidden.shape[1])[..., None], 0.0)
        return hidden, latent_lengths

    def _prefix_pad_latent(self, latent, lengths, mel_width):
        projected = self.latent_projector(latent.float()).to(
            dtype=self.acoustic.time_embed.time_mlp[0].weight.dtype
        )
        batch, latent_width, dim = projected.shape
        text = projected.new_zeros(batch, mel_width, dim)
        take = min(latent_width, mel_width)
        text[:, :take] = projected[:, :take]
        valid = _valid_mask(lengths.clamp_max(take), take)
        text[:, :take] = text[:, :take].masked_fill(~valid[..., None], 0.0)
        return text

    @torch.no_grad()
    def sample_mel(self, noisy_mel, mel_lengths, text_embed, text_mask=None,
                   steps=8, cfg_strength=0.5, seed=0):
        if steps < 1 or cfg_strength < 0:
            raise ValueError('steps must be positive and cfg_strength must be nonnegative')
        generator = torch.Generator(device='cpu').manual_seed(int(seed))
        state = torch.randn(noisy_mel.shape, generator=generator,
                            dtype=noisy_mel.dtype).to(noisy_mel.device)
        mel_lengths = mel_lengths.to(device=noisy_mel.device, dtype=torch.long)
        mask = _valid_mask(mel_lengths, noisy_mel.shape[1])
        clean_cond = torch.zeros_like(noisy_mel)
        for index in range(int(steps)):
            time = torch.full((state.shape[0],), index / steps,
                              device=state.device, dtype=state.dtype)
            pred = self.acoustic.forward_with_text_embedding(
                state, clean_cond, noisy_mel, text_embed, time,
                text_mask=text_mask, mask=mask,
            )
            if cfg_strength:
                null = self.acoustic.forward_with_text_embedding(
                    state, clean_cond, torch.zeros_like(noisy_mel),
                    torch.zeros_like(text_embed), time,
                    text_mask=text_mask, mask=mask,
                )
                pred = pred + float(cfg_strength) * (pred - null)
            state = state + pred.float() / float(steps)
        return state.masked_fill(~mask[..., None], 0.0)

    def forward(self, batch, p_pred=0.0, p_drop=0.2, forced_modes=None,
                ntp_weight=0.0, fm_weight=1.0):
        if p_pred:
            raise ValueError('CTCLatentCFM does not support predicted semantic tokens')
        if float(ntp_weight) != 0.0:
            raise ValueError('CTCLatentCFM has no semantic CE target; set ntp_weight=0')
        latent, latent_lengths = self.encode_ctc_latent(batch)
        clean = batch['clean_mel']
        noisy = batch['noisy_mel']
        batch_size, mel_width = clean.shape[:2]
        if forced_modes is None:
            modes = torch.where(
                torch.rand(batch_size, device=clean.device) < float(p_drop),
                torch.full((batch_size,), 2, device=clean.device, dtype=torch.long),
                torch.zeros((batch_size,), device=clean.device, dtype=torch.long),
            )
        else:
            modes = forced_modes.to(device=clean.device, dtype=torch.long)
        drop = modes.eq(2)
        text = self._prefix_pad_latent(latent, latent_lengths, mel_width)
        text_mask = _valid_mask(latent_lengths.clamp_max(mel_width), mel_width)
        noisy_cond = torch.where(drop[:, None, None], torch.zeros_like(noisy), noisy)
        text = torch.where(drop[:, None, None], torch.zeros_like(text), text)
        time = torch.rand(batch_size, device=clean.device, dtype=clean.dtype)
        noise = torch.randn_like(clean)
        state = (1.0 - time[:, None, None]) * noise + time[:, None, None] * clean
        target = clean - noise
        mel_mask = _valid_mask(batch['mel_lengths'].to(clean.device, dtype=torch.long), mel_width)
        clean_cond = torch.zeros_like(clean)
        prediction = self.acoustic.forward_with_text_embedding(
            x=state, cond=clean_cond, cond_noisy=noisy_cond,
            text_embed=text, time=time, text_mask=text_mask, mask=mel_mask,
        )
        element_loss = (prediction.float() - target.float()).square().mean(-1)
        per_sample = (element_loss * mel_mask).sum(1) / mel_mask.sum(1).clamp_min(1)
        fm_loss = per_sample.mean()
        loss = float(fm_weight) * fm_loss
        # Keep the shared trainer's token-weighted metrics well-defined even
        # though this frozen-CTC condition has no semantic CE objective.
        token_count = torch.tensor(batch_size, device=clean.device, dtype=torch.long)
        zeros = torch.zeros(batch_size, device=clean.device, dtype=torch.long)
        return loss, {
            'ntp_loss': fm_loss.detach().new_zeros(()),
            'semantic_loss': fm_loss.detach().new_zeros(()),
            'dlm_loss': fm_loss.detach().new_zeros(()),
            'fm_loss': fm_loss.detach(),
            'token_accuracy': fm_loss.detach().new_zeros(()),
            'token_count': token_count,
            'masked_token_count': token_count,
            'modes': modes.detach(),
            'fm_per_sample': per_sample.detach(),
            'generated_lengths': zeros,
            'generation_capped': torch.zeros_like(zeros),
        }


def build_ctc_latent_cfm(cfg, device='cpu'):
    opts = cfg['model']
    mixed = cfg['optim'].get('mixed_precision', 'bf16')
    dtype = torch.bfloat16 if mixed == 'bf16' else torch.float32
    model = CTCLatentCFM(
        ctc_path=cfg['ctc_path'],
        ctc_hidden_size=opts.get('ctc_hidden_size', 1024),
        ctc_condition_source=opts.get('ctc_condition_source', 'noisy'),
        cfm_dim=opts['cfm_dim'],
        cfm_depth=opts['cfm_depth'],
        cfm_heads=opts['cfm_heads'],
        cfm_ff_mult=opts['cfm_ff_mult'],
        cfm_text_dim=opts['cfm_text_dim'],
        cfm_conv_layers=opts['cfm_conv_layers'],
        latent_projector_hidden_size=opts['latent_projector_hidden_size'],
        checkpoint_activations=opts['cfm_checkpoint_activations'],
        torch_dtype=dtype,
    )
    return model.to(device)


__all__ = ['CTCLatentCFM', 'build_ctc_latent_cfm']
