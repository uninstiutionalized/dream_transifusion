"""Waveform training adapter for Qwen3 MoT GSE and the existing pair loader."""
from __future__ import annotations

import torch
import torchaudio.functional as AF
from torch import nn
from torch.nn import functional as F

from enhance_dream.condition_encoder import FusionConditionEncoder
from enhance_dream.mot_transfusion import MoTTransfusion, IGNORE_INDEX


class GSEMel(nn.Module):
    """SenSE/BigVGAN log-magnitude mel: 24 kHz, 100 bands, hop 256.

    Features are extracted before batch padding, so reflected end frames do not
    change when another utterance in the batch is longer. The current recipe
    loads source files directly at 24 kHz; other input rates are also supported.
    """
    def __init__(self):
        super().__init__()
        from librosa.filters import mel
        self.register_buffer("basis", torch.from_numpy(mel(sr=24000, n_fft=1024, n_mels=100)))
        self.register_buffer("window", torch.hann_window(1024))

    @torch.no_grad()
    def forward(self, waveform, sample_rate):
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            waveform = waveform.float()
            if sample_rate != 24000:
                waveform = AF.resample(waveform, sample_rate, 24000)
            # Very short utterances still need one valid STFT frame.
            if waveform.shape[-1] <= 384:
                waveform = F.pad(waveform, (0, 385-waveform.shape[-1]))
            waveform = F.pad(waveform.unsqueeze(1), (384, 384), mode="reflect").squeeze(1)
            spec = torch.stft(waveform, n_fft=1024, hop_length=256, win_length=1024,
                              window=self.window.float(), center=False, return_complex=True)
            magnitude = (spec.real.square() + spec.imag.square() + 1e-9).sqrt()
            return (self.basis.float() @ magnitude).clamp_min(1e-5).log().transpose(1, 2)


class MoTGSE(nn.Module):
    """Joint S3 NTP + clean mel flow training with a degraded audio condition."""
    is_audio_only = True
    is_mot_gse = True
    generation_mode = "autoregressive_and_flow"

    def __init__(self, *, qwen_path, condition_kwargs, torch_dtype=torch.bfloat16,
                 ntp_loss_weight=1.0, flow_loss_weight=1.0, flow_mode="gaussian"):
        super().__init__()
        self.model = MoTTransfusion.from_pretrained(
            qwen_path, dtype=torch_dtype, flow_dim=100,
            ntp_loss_weight=ntp_loss_weight, flow_loss_weight=flow_loss_weight,
            flow_mode=flow_mode)
        self.model.use_s3_io()
        condition_kwargs = dict(condition_kwargs)
        condition_kwargs["dropout"] = condition_kwargs.pop("condition_dropout")
        self.condition_encoder = FusionConditionEncoder(
            hidden_size=self.model.config.hidden_size, **condition_kwargs)
        self.condition_encoder.freeze_feature_extractors()
        self.mel_spec = GSEMel()

    @property
    def device(self):
        return self.model.device

    def prepare_audio(self, source_audio, clean_audio, sample_rate, valid_lengths, code_lengths):
        conditions, clean_mels, noisy_mels = [], [], []
        for row, length in enumerate(valid_lengths.tolist()):
            noisy = source_audio[row:row+1, :length]
            conditions.append(self.condition_encoder(noisy, sample_rate=sample_rate,
                                                     target_len=int(code_lengths[row]))[0])
            clean_mels.append(self.mel_spec(clean_audio[row:row+1, :length], sample_rate)[0])
            noisy_mels.append(self.mel_spec(noisy, sample_rate)[0])
        def pack(rows):
            lengths = torch.tensor([len(x) for x in rows], device=self.device)
            padded = nn.utils.rnn.pad_sequence(rows, batch_first=True)
            mask = torch.arange(padded.shape[1], device=self.device)[None] < lengths[:, None]
            return padded, mask
        condition, condition_mask = pack(conditions)
        target, flow_mask = pack(clean_mels)
        noisy, _ = pack(noisy_mels)
        return condition, condition_mask, target, noisy, flow_mask

    def forward(self, *, source_audio, clean_audio, clean_codes, source_sample_rate,
                code_lengths=None, valid_lengths=None, **_token_trainer_args):
        # All trainable computation, including the Whisper layer mixture, stays
        # inside this forward for Accelerator/DDP and gradient accumulation.
        source_audio = source_audio.to(self.device)
        clean_audio = clean_audio.to(self.device)
        batch, samples = source_audio.shape
        if clean_audio.shape != source_audio.shape:
            raise ValueError("Aligned clean/degraded waveform shapes must match")
        if valid_lengths is None:
            valid_lengths = torch.full((batch,), samples, device=self.device, dtype=torch.long)
        if code_lengths is None:
            code_lengths = torch.full((batch,), clean_codes.shape[1], device=self.device, dtype=torch.long)
        if ((valid_lengths <= 0) | (valid_lengths > samples)).any():
            raise ValueError("Invalid waveform lengths")
        condition, cond_mask, target, noisy, flow_mask = self.prepare_audio(
            source_audio, clean_audio, source_sample_rate, valid_lengths, code_lengths)
        ids, labels, token_mask = self.model.prepare_semantic_teacher_forcing(clean_codes, code_lengths)
        flow_inputs = ({"flow_source": noisy} if self.model.config.flow_mode == "noisy_bridge"
                       else {"noisy_flow_condition": noisy})
        out = self.model(semantic_input_ids=ids, semantic_labels=labels,
                         semantic_attention_mask=token_mask, condition_embeds=condition,
                         condition_mask=cond_mask, flow_target=target,
                         flow_attention_mask=flow_mask, **flow_inputs)
        if not torch.isfinite(out.loss):
            raise FloatingPointError("MoT NTP/flow loss is non-finite")
        with torch.no_grad():
            valid = labels[:, 1:] != IGNORE_INDEX
            logits = out.semantic_logits[:, :-1].float()
            selected, targets = logits[valid], labels[:, 1:][valid]
            predictions = selected.argmax(-1)
            counts = torch.bincount(predictions, minlength=self.model.config.s3_vocab_size)
            per_token = F.cross_entropy(logits.transpose(1, 2), labels[:, 1:],
                                        ignore_index=IGNORE_INDEX, reduction="none")
            diagnostics = {
                "ntp_loss": out.ntp_loss.item(), "flow_loss": out.flow_loss.item(),
                "token_acc": predictions.eq(targets).float().mean().item(),
                "top5_acc": selected.topk(5, -1).indices.eq(targets[:, None]).any(-1).float().mean().item(),
                "prediction_mode_fraction": (counts.max() / targets.numel()).item(),
                "prediction_entropy": -(selected.softmax(-1) * selected.log_softmax(-1)).sum(-1).mean().item(),
                "masked_tokens": float(targets.numel()), "ntp_tokens": float(targets.numel()),
                "flow_frames": float(flow_mask.sum()), "nonfinite_logits": 0.0,
                "sequence_length": float(condition.shape[1] + ids.shape[1] + target.shape[1]),
                "per_sample_loss": (per_token.sum(-1) / valid.sum(-1).clamp_min(1)).cpu().tolist(),
            }
            def frame_mean(value):
                return value.mean(-1).masked_select(flow_mask).mean()
            diagnostics["flow/time_mean"] = out.flow_time.mean().item()
            diagnostics["flow/predicted_velocity_rms"] = frame_mean(out.flow_velocity.float().square()).sqrt().item()
            diagnostics["flow/noisy_clean_mse"] = frame_mean((target-noisy).square()).item()
            if self.model.config.flow_mode == "noisy_bridge":
                error = (out.flow_velocity.float() - (target-noisy)).square()
                diagnostics["flow/relative_velocity_mse"] = (
                    out.flow_loss / frame_mean((target-noisy).square()).clamp_min(1e-8)).item()
                # Local extrapolation from a teacher-forced interpolation point;
                # this is not an ODE rollout metric or an enhancement score.
                diagnostics["flow/interpolation_endpoint_mse"] = frame_mean(
                    error * (1-out.flow_time[:, None, None]).square()).item()
        return out.loss, diagnostics

    @torch.no_grad()
    def flow_probe(self, *, source_audio, clean_audio, clean_codes, source_sample_rate,
                   valid_lengths, code_lengths, steps=8):
        """Fixed-sample ODE diagnostic with oracle S3; no clean mel enters sampling."""
        condition, cond_mask, target, noisy, flow_mask = self.prepare_audio(
            source_audio.to(self.device), clean_audio.to(self.device), source_sample_rate,
            valid_lengths, code_lengths)
        ids, _, token_mask = self.model.prepare_semantic_teacher_forcing(clean_codes, code_lengths)
        inputs = ({"flow_source": noisy} if self.model.config.flow_mode == "noisy_bridge"
                  else {"noisy_flow_condition": noisy})
        sampled = self.model.sample_flow(
            semantic_input_ids=ids, num_frames=target.shape[1], steps=steps,
            condition_embeds=condition, condition_mask=cond_mask,
            semantic_attention_mask=token_mask, flow_attention_mask=flow_mask, **inputs)
        def mean(value):
            return value.mean(-1).masked_select(flow_mask).mean()
        before = mean((noisy-target).square())
        after = mean((sampled-target).square())
        metrics = {"noisy_mel_mse": before.item(), "sampled_mel_mse": after.item(),
                   "sampled_mel_mae": mean((sampled-target).abs()).item(),
                   "mse_improvement_db": (10*torch.log10(before.clamp_min(1e-8)/after.clamp_min(1e-8))).item(),
                   "ode_steps": float(steps)}
        mels = {"noisy": noisy[0].float().cpu(), "sampled": sampled[0].float().cpu(),
                "clean": target[0].float().cpu()}
        return metrics, mels
