"""Original SenSE CFM with a continuous semantic condition.

This is intentionally a small wrapper around the original SenSE DiT.  The
flow input, noisy-Mel condition, timestep embedding, DiT blocks and output
head stay unchanged.  Only the discrete S3 ``text`` embedding is replaced by
the Native Audio DLM hidden states projected to SenSE's ``text_dim`` and
prefix-padded to the Mel sequence, exactly where the original text embedding
was placed.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from enhance_dream.native_audio_dlm import NativeAudioDLM
from enhance_dream.sense_flow_decoder import _bootstrap_sense_inference_modules

_bootstrap_sense_inference_modules()
from sense.model.backbones.dit import DiT  # noqa: E402


def _valid_mask(lengths: torch.Tensor, width: int) -> torch.BoolTensor:
    return torch.arange(width, device=lengths.device)[None] < lengths[:, None]


def _sample_modes(batch: int, p_drop: float, device: torch.device) -> torch.LongTensor:
    if not 0.0 <= p_drop <= 1.0:
        raise ValueError(f"Invalid condition drop probability: {p_drop}")
    draw = torch.rand(batch, device=device)
    return torch.where(
        draw < p_drop,
        torch.full((batch,), 2, device=device, dtype=torch.long),
        torch.zeros(batch, device=device, dtype=torch.long),
    )


class ContinuousLatentProjector(nn.Module):
    """Map Native DLM hidden states into SenSE's 512-D text condition."""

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


class NativeLatentCFM(nn.Module):
    """Native semantic encoder feeding the unmodified SenSE CFM layout.

    The semantic branch produces a continuous hidden stream at S3 positions.
    ``latent_projector`` maps it to ``text_dim`` and prefix-pads it to the
    Mel-frame width.  The original DiT then consumes
    ``[flow, clean_cond, noisy_cond, text]`` through its unchanged
    ``InputEmbedding`` and timestep/AdaLN path.
    """

    semantic_architecture = "native_latent_cfm"
    semantic_fm_conditioning = "continuous_latent"
    noisy_mel_layout = "concat"
    use_noisy_mel = True

    def __init__(
        self,
        *,
        whisper_path: str,
        codebook_size: int = 4096,
        native_hidden_size: int = 768,
        native_num_layers: int = 19,
        native_num_attention_heads: int = 12,
        native_num_key_value_heads: int = 4,
        native_intermediate_size: int = 3008,
        native_rope_theta: float = 1_000_000.0,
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
        self.codebook_size = int(codebook_size)
        self.mel_dim = 100
        self.semantic_fm_grad = True

        # This is the existing scratch Native Audio DLM.  Its output hidden
        # states, rather than its logits, are the continuous condition for the
        # CFM.  Whisper remains frozen inside the condition encoder, matching
        # the existing Native DLM training recipe.
        self.semantic = NativeAudioDLM(
            wavlm_path=whisper_path,
            wavlm_sample_rate=16000,
            audio_codebook_size=self.codebook_size,
            condition_mode="semantic",
            semantic_backbone="whisper",
            fusion_mode="concat_mlp",
            condition_time_mode="semantic_native",
            condition_rate_hz=50.0,
            fusion_hidden_size=1024,
            fusion_num_layers=2,
            fusion_num_heads=8,
            fusion_ffn_size=4096,
            condition_dropout=0.0,
            sample_rate=24000,
            mel_n_fft=1024,
            mel_hop_length=320,
            mel_n_mels=128,
            whisper_path=whisper_path,
            whisper_sample_rate=16000,
            torch_dtype=torch_dtype,
            hidden_size=native_hidden_size,
            num_layers=native_num_layers,
            num_attention_heads=native_num_attention_heads,
            num_key_value_heads=native_num_key_value_heads,
            intermediate_size=native_intermediate_size,
            rope_theta=native_rope_theta,
            attention_dropout=0.0,
        )
        self.latent_projector = ContinuousLatentProjector(
            native_hidden_size, latent_projector_hidden_size, cfm_text_dim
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
        # Discrete text embedding is deliberately unused: continuous latent
        # projection is the replacement at exactly that input location.
        self.acoustic.text_embed.requires_grad_(False)
        self.initialization = {
            "architecture": self.semantic_architecture,
            "semantic": "native_audio_dlm_scratch",
            "cfm": f"sense_dit_{cfm_dim}x{cfm_depth}",
            "latent_projector": f"{native_hidden_size}->{latent_projector_hidden_size}->{cfm_text_dim}",
        }

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def named_branch_parameters(self):
        groups = {"semantic": [], "acoustic": []}
        for name, parameter in self.semantic.named_parameters():
            if parameter.requires_grad:
                groups["semantic"].append((f"semantic.{name}", parameter))
        for name, parameter in self.latent_projector.named_parameters():
            if parameter.requires_grad:
                groups["semantic"].append((f"latent_projector.{name}", parameter))
        for name, parameter in self.acoustic.named_parameters():
            if parameter.requires_grad:
                groups["acoustic"].append((f"acoustic.{name}", parameter))
        return groups

    def encode_semantic_latent(self, batch):
        source = batch["source_audio"]
        codes = batch["codes"].long()
        code_lengths = batch["code_lengths"].to(device=self.device, dtype=torch.long)
        wave_lengths = torch.as_tensor(
            batch["wave_lengths"], device=self.device, dtype=torch.long
        )
        packed = self.semantic.pack_training_batch(
            source_audio=source,
            clean_codes=codes,
            source_sample_rate=24000,
            mask_ratio=0.5,
            mask_pattern="mixed",
            span_mask_min=5,
            span_mask_max=50,
            code_lengths=code_lengths,
            valid_lengths=wave_lengths,
        )
        logits, hidden = self.semantic.forward_audio_logits(
            packed.inputs_embeds, packed.attention_mask, packed.position_ids
        )
        semantic_loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            packed.labels.reshape(-1),
            ignore_index=-100,
        )
        selected = packed.target_mask
        selected_logits = logits[selected].float()
        selected_labels = packed.labels[selected]
        token_accuracy = selected_logits.argmax(-1).eq(selected_labels).float().mean()

        start = packed.target_offset
        width = codes.shape[1]
        latent = hidden[:, start:start + width]
        valid = _valid_mask(code_lengths, width)
        latent = latent.masked_fill(~valid[..., None], 0.0)
        return semantic_loss, token_accuracy.detach(), valid.sum().detach(), latent, code_lengths

    def _prefix_pad_latent(
        self, latent: torch.Tensor, lengths: torch.Tensor, mel_width: int
    ) -> torch.Tensor:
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
    def generate_from_audio(self, source_audio, wave_lengths, token_caps, steps: int = 2):
        """Masked Native-DLM decoding followed by a final latent re-encode."""
        if steps < 1:
            raise ValueError("semantic decoding steps must be positive")
        caps = token_caps.to(device=self.device, dtype=torch.long).reshape(-1)
        lengths = torch.as_tensor(wave_lengths, device=self.device, dtype=torch.long)
        width = int(caps.max().item())
        condition, condition_mask = self.semantic._encode_condition_with_mask(
            source_audio,
            sample_rate=24000,
            target_len=width,
            valid_lengths=lengths,
            code_lengths=caps,
        )
        valid = _valid_mask(caps, width)
        target = torch.zeros((caps.shape[0], width), device=self.device, dtype=torch.long)
        masked = valid.clone()
        self.semantic.eval()
        for step in range(int(steps)):
            ids = target.masked_fill(masked, self.semantic.mask_token_id)
            packed = self.semantic.pack_sequence(
                condition, ids, condition_mask=condition_mask, target_lengths=caps
            )
            logits, _ = self.semantic.forward_audio_logits(
                packed.inputs_embeds, packed.attention_mask, packed.position_ids
            )
            logits = logits[:, packed.target_offset:packed.target_offset + width, :self.codebook_size].float()
            probs = logits.softmax(-1)
            prediction = logits.argmax(-1)
            confidence = probs.gather(-1, prediction[..., None]).squeeze(-1)
            for row in range(target.shape[0]):
                positions = masked[row].nonzero(as_tuple=False).flatten()
                if positions.numel() == 0:
                    continue
                previous = int(caps[row].item() * step / steps)
                desired = int(caps[row].item() * (step + 1) / steps)
                count = positions.numel() if step == steps - 1 else max(1, desired - previous)
                chosen = positions[torch.topk(confidence[row, positions], k=min(count, positions.numel())).indices]
                target[row, chosen] = prediction[row, chosen]
                masked[row, chosen] = False

        # Re-encode the committed IDs. This is the crucial difference from the
        # old dlm_latent path: the CFM always receives a complete continuous
        # latent corresponding to the final semantic sequence.
        packed = self.semantic.pack_sequence(
            condition, target, condition_mask=condition_mask, target_lengths=caps
        )
        _, hidden = self.semantic.forward_audio_logits(
            packed.inputs_embeds, packed.attention_mask, packed.position_ids
        )
        latent = hidden[:, packed.target_offset:packed.target_offset + width]
        latent = latent.masked_fill(~valid[..., None], 0.0)
        return target, caps, latent

    @torch.no_grad()
    def sample_mel(
        self,
        noisy_mel,
        mel_lengths,
        text_embed,
        text_mask=None,
        steps=8,
        cfg_strength=0.5,
        seed=0,
    ):
        """Euler CFM sampling with the original DiT and continuous text input."""
        if steps < 1 or cfg_strength < 0:
            raise ValueError("steps must be positive and cfg_strength must be nonnegative")
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        state = torch.randn(noisy_mel.shape, generator=generator, dtype=noisy_mel.dtype).to(noisy_mel.device)
        mel_lengths = mel_lengths.to(device=noisy_mel.device, dtype=torch.long)
        mask = _valid_mask(mel_lengths, noisy_mel.shape[1])
        clean_cond = torch.zeros_like(noisy_mel)
        for index in range(int(steps)):
            time = torch.full((state.shape[0],), index / steps, device=state.device, dtype=state.dtype)
            pred = self.acoustic.forward_with_text_embedding(
                state, clean_cond, noisy_mel, text_embed, time, text_mask=text_mask, mask=mask
            )
            if cfg_strength:
                null = self.acoustic.forward_with_text_embedding(
                    state, clean_cond, torch.zeros_like(noisy_mel), torch.zeros_like(text_embed),
                    time, text_mask=text_mask, mask=mask
                )
                pred = pred + float(cfg_strength) * (pred - null)
            state = state + pred.float() / float(steps)
        return state.masked_fill(~mask[..., None], 0.0)

    def forward(
        self,
        batch,
        p_pred=0.0,
        p_drop=0.2,
        forced_modes=None,
        ntp_weight=1.0,
        fm_weight=1.0,
    ):
        if p_pred:
            raise ValueError("NativeLatentCFM has no discrete predicted-token mode; set pred_condition_prob=0")
        semantic_loss, token_accuracy, token_count, latent, code_lengths = self.encode_semantic_latent(batch)
        clean = batch["clean_mel"]
        noisy = batch["noisy_mel"]
        batch_size, mel_width = clean.shape[:2]
        if forced_modes is None:
            modes = _sample_modes(batch_size, p_drop, clean.device)
        else:
            modes = forced_modes.to(device=clean.device, dtype=torch.long)
        drop = modes.eq(2)
        text = self._prefix_pad_latent(latent, code_lengths, mel_width)
        text_mask = _valid_mask(code_lengths.clamp_max(mel_width), mel_width)
        noisy_cond = torch.where(drop[:, None, None], torch.zeros_like(noisy), noisy)
        text = torch.where(drop[:, None, None], torch.zeros_like(text), text)

        time = torch.rand(batch_size, device=clean.device, dtype=clean.dtype)
        noise = torch.randn_like(clean)
        state = (1.0 - time[:, None, None]) * noise + time[:, None, None] * clean
        target = clean - noise
        mel_mask = _valid_mask(batch["mel_lengths"].to(clean.device, dtype=torch.long), mel_width)
        # Canonical enhancement CFM masks the clean reference completely; the
        # observed noisy Mel is the only acoustic condition.
        clean_cond = torch.zeros_like(clean)
        prediction = self.acoustic.forward_with_text_embedding(
            x=state,
            cond=clean_cond,
            cond_noisy=noisy_cond,
            text_embed=text,
            time=time,
            text_mask=text_mask,
            mask=mel_mask,
        )
        element_loss = (prediction.float() - target.float()).square().mean(-1)
        per_sample = (element_loss * mel_mask).sum(1) / mel_mask.sum(1).clamp_min(1)
        fm_loss = per_sample.mean()
        loss = float(ntp_weight) * semantic_loss + float(fm_weight) * fm_loss
        zeros = torch.zeros(batch_size, device=clean.device, dtype=torch.long)
        return loss, {
            "ntp_loss": semantic_loss.detach(),
            "semantic_loss": semantic_loss.detach(),
            "dlm_loss": semantic_loss.detach(),
            "fm_loss": fm_loss.detach(),
            "token_accuracy": token_accuracy,
            "token_count": token_count,
            "masked_token_count": token_count,
            "modes": modes.detach(),
            "fm_per_sample": per_sample.detach(),
            "generated_lengths": zeros,
            "generation_capped": torch.zeros_like(zeros),
        }


def build_native_latent_cfm(cfg, device="cpu"):
    opts = cfg["model"]
    mixed = cfg["optim"].get("mixed_precision", "bf16")
    dtype = torch.bfloat16 if mixed == "bf16" else torch.float32
    model = NativeLatentCFM(
        whisper_path=cfg["whisper_path"],
        codebook_size=opts["codebook_size"],
        native_hidden_size=opts["acoustic_hidden_size"],
        native_num_layers=opts["acoustic_num_hidden_layers"],
        native_num_attention_heads=opts["acoustic_num_attention_heads"],
        native_num_key_value_heads=opts["acoustic_num_key_value_heads"],
        native_intermediate_size=opts["acoustic_intermediate_size"],
        native_rope_theta=opts["acoustic_rope_theta"],
        cfm_dim=opts["cfm_dim"],
        cfm_depth=opts["cfm_depth"],
        cfm_heads=opts["cfm_heads"],
        cfm_ff_mult=opts["cfm_ff_mult"],
        cfm_text_dim=opts["cfm_text_dim"],
        cfm_conv_layers=opts["cfm_conv_layers"],
        latent_projector_hidden_size=opts["latent_projector_hidden_size"],
        checkpoint_activations=opts["cfm_checkpoint_activations"],
        torch_dtype=dtype,
    )
    return model.to(device)


__all__ = ["NativeLatentCFM", "build_native_latent_cfm"]
