from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from enhance_dream.condition_encoder import FusionConditionEncoder


IGNORE_ID = -100


@dataclass
class ARPackedBatch:
    inputs_embeds: torch.Tensor
    attention_mask: torch.BoolTensor
    position_ids: torch.LongTensor
    labels: torch.LongTensor
    target_mask: torch.BoolTensor
    target_offset: int


def _position_ids_from_attention(attention_mask: torch.Tensor) -> torch.Tensor:
    position_ids = attention_mask.long().cumsum(dim=-1) - 1
    position_ids.masked_fill_(~attention_mask, 1)
    return position_ids


class NativeAudioAR(nn.Module):
    """Randomly initialized causal LLaMA that predicts clean audio tokens.

    Sequence layout:
    ``BOS + condition embeddings + COND_END + clean codes + TOKEN_EOS``.
    Condition frames and padding use label ``-100``; HuggingFace causal LM
    applies the standard next-token shift.
    """

    is_audio_only = True
    generation_mode = "autoregressive"

    def __init__(
        self,
        *,
        wavlm_path: str,
        wavlm_sample_rate: int,
        audio_codebook_size: int,
        condition_mode: str,
        semantic_backbone: str,
        fusion_mode: str,
        condition_time_mode: str,
        condition_rate_hz: float,
        fusion_hidden_size: int,
        fusion_num_layers: int,
        fusion_num_heads: int,
        fusion_ffn_size: int,
        condition_dropout: float,
        sample_rate: int,
        mel_n_fft: int,
        mel_hop_length: int,
        mel_n_mels: int,
        torch_dtype: torch.dtype,
        wavlm_layer_weighting: bool = False,
        wavlm_layer_weighting_init: str = "uniform",
        whisper_path: str | None = None,
        whisper_sample_rate: int = 16000,
        whisper_layer_weighting: bool = False,
        whisper_layer_weighting_init: str = "uniform",
        hidden_size: int = 768,
        num_layers: int = 19,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 4,
        intermediate_size: int = 3008,
        rope_theta: float = 1_000_000.0,
        attention_dropout: float = 0.0,
        max_position_embeddings: int = 4096,
    ):
        super().__init__()
        self.audio_codebook_size = int(audio_codebook_size)
        self.bos_token_id = self.audio_codebook_size
        self.cond_end_token_id = self.audio_codebook_size + 1
        self.eos_token_id = self.audio_codebook_size + 2
        self.vocab_size = self.audio_codebook_size + 3
        self.hidden_size = int(hidden_size)
        self.max_position_embeddings = int(max_position_embeddings)

        config = LlamaConfig(
            vocab_size=self.vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            rms_norm_eps=1e-6,
            rope_theta=rope_theta,
            attention_dropout=attention_dropout,
            hidden_act="silu",
            max_position_embeddings=max_position_embeddings,
            use_cache=True,
            tie_word_embeddings=False,
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.eos_token_id,
        )
        self.llama = LlamaForCausalLM(config)
        self.condition_encoder = FusionConditionEncoder(
            hidden_size=hidden_size,
            condition_mode=condition_mode,
            semantic_backbone=semantic_backbone,
            fusion_mode=fusion_mode,
            condition_time_mode=condition_time_mode,
            condition_rate_hz=condition_rate_hz,
            fusion_hidden_size=fusion_hidden_size,
            fusion_num_layers=fusion_num_layers,
            fusion_num_heads=fusion_num_heads,
            fusion_ffn_size=fusion_ffn_size,
            dropout=condition_dropout,
            sample_rate=sample_rate,
            mel_n_fft=mel_n_fft,
            mel_hop_length=mel_hop_length,
            mel_n_mels=mel_n_mels,
            wavlm_path=wavlm_path,
            wavlm_sample_rate=wavlm_sample_rate,
            wavlm_layer_weighting=wavlm_layer_weighting,
            wavlm_layer_weighting_init=wavlm_layer_weighting_init,
            whisper_path=whisper_path,
            whisper_sample_rate=whisper_sample_rate,
            whisper_layer_weighting=whisper_layer_weighting,
            whisper_layer_weighting_init=whisper_layer_weighting_init,
        )
        self.llama.to(dtype=torch_dtype)
        self.condition_encoder.freeze_feature_extractors()

    @property
    def device(self) -> torch.device:
        return self.llama.model.embed_tokens.weight.device

    def _embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        return self.llama.model.embed_tokens(ids.to(device=self.device, dtype=torch.long))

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
        embed_dtype = self.llama.model.embed_tokens.weight.dtype
        if valid_lengths is None:
            embeds = self.condition_encoder(audio, sample_rate=sample_rate, target_len=target_len)
            return embeds.to(device=self.device, dtype=embed_dtype), None

        mono = audio.mean(dim=1) if audio.dim() == 3 else audio
        lengths = valid_lengths.to(device=mono.device, dtype=torch.long)
        pieces: list[torch.Tensor] = []
        for index in range(mono.shape[0]):
            sample_target = int(code_lengths[index]) if code_lengths is not None else target_len
            piece = self.condition_encoder(
                mono[index : index + 1, : int(lengths[index])],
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

    def pack_prefix(
        self,
        condition_embeds: torch.Tensor,
        condition_mask: torch.BoolTensor | None = None,
    ) -> ARPackedBatch:
        """Pack ``BOS + condition + COND_END`` for generation."""
        batch_size, cond_len, _ = condition_embeds.shape
        special = lambda token: self._embed_ids(
            torch.full((batch_size, 1), token, device=self.device, dtype=torch.long)
        )
        inputs = torch.cat([special(self.bos_token_id), condition_embeds, special(self.cond_end_token_id)], dim=1)
        if condition_mask is None:
            condition_mask = torch.ones((batch_size, cond_len), dtype=torch.bool, device=self.device)
        else:
            condition_mask = condition_mask.to(device=self.device, dtype=torch.bool)
        ones = torch.ones((batch_size, 1), dtype=torch.bool, device=self.device)
        attention = torch.cat([ones, condition_mask, ones], dim=1)
        positions = _position_ids_from_attention(attention)
        empty_labels = torch.full(inputs.shape[:2], IGNORE_ID, dtype=torch.long, device=self.device)
        empty_mask = torch.zeros(inputs.shape[:2], dtype=torch.bool, device=self.device)
        return ARPackedBatch(inputs, attention, positions, empty_labels, empty_mask, cond_len + 2)

    def pack_sequence(
        self,
        condition_embeds: torch.Tensor,
        target_ids: torch.LongTensor,
        condition_mask: torch.BoolTensor | None = None,
        target_lengths: torch.LongTensor | None = None,
    ) -> ARPackedBatch:
        """Pack a full training sequence including target tokens and EOS.

        ``target_ids`` already includes the EOS token as the last valid symbol
        of each row. ``target_lengths`` counts those valid symbols (codes + EOS).
        """
        batch_size, cond_len, _ = condition_embeds.shape
        special = lambda token: self._embed_ids(
            torch.full((batch_size, 1), token, device=self.device, dtype=torch.long)
        )
        target_ids = target_ids.to(device=self.device, dtype=torch.long)
        target_len = int(target_ids.shape[1])
        inputs = torch.cat(
            [
                special(self.bos_token_id),
                condition_embeds,
                special(self.cond_end_token_id),
                self._embed_ids(target_ids),
            ],
            dim=1,
        )
        target_offset = cond_len + 2
        if condition_mask is None:
            condition_mask = torch.ones((batch_size, cond_len), dtype=torch.bool, device=self.device)
        else:
            condition_mask = condition_mask.to(device=self.device, dtype=torch.bool)
        if target_lengths is None:
            target_attention = torch.ones((batch_size, target_len), dtype=torch.bool, device=self.device)
        else:
            target_lengths = target_lengths.to(device=self.device, dtype=torch.long)
            target_attention = torch.arange(target_len, device=self.device).unsqueeze(0) < target_lengths.unsqueeze(1)
        ones = torch.ones((batch_size, 1), dtype=torch.bool, device=self.device)
        attention = torch.cat([ones, condition_mask, ones, target_attention], dim=1)
        positions = _position_ids_from_attention(attention)
        labels = torch.full(inputs.shape[:2], IGNORE_ID, dtype=torch.long, device=self.device)
        labels[:, target_offset : target_offset + target_len] = target_ids.masked_fill(~target_attention, IGNORE_ID)
        return ARPackedBatch(inputs, attention, positions, labels, target_attention, target_offset)

    def pack_training_batch(
        self,
        source_audio,
        clean_codes,
        source_sample_rate,
        code_lengths=None,
        valid_lengths=None,
    ) -> ARPackedBatch:
        clean_codes = clean_codes.to(self.device).long()
        batch_size, length = clean_codes.shape
        if code_lengths is not None:
            code_lengths = code_lengths.to(device=self.device, dtype=torch.long)
            code_lengths = torch.clamp(code_lengths, min=1, max=length)
        else:
            code_lengths = torch.full((batch_size,), length, dtype=torch.long, device=self.device)

        condition, condition_mask = self._encode_condition_with_mask(
            source_audio,
            sample_rate=source_sample_rate,
            target_len=length,
            valid_lengths=valid_lengths,
            code_lengths=code_lengths,
        )
        target_lengths = code_lengths + 1
        max_target = int(target_lengths.max().item())
        target_ids = torch.zeros((batch_size, max_target), dtype=torch.long, device=self.device)
        for row, code_len in enumerate(code_lengths.tolist()):
            target_ids[row, :code_len] = clean_codes[row, :code_len]
            target_ids[row, code_len] = self.eos_token_id
        return self.pack_sequence(
            condition,
            target_ids,
            condition_mask=condition_mask,
            target_lengths=target_lengths,
        )

    def forward_audio_logits(
        self,
        inputs_embeds,
        attention_mask,
        position_ids,
        past_key_values=None,
        use_cache: bool = False,
    ):
        outputs = self.llama(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        )
        return outputs.logits, outputs.past_key_values

    def forward(
        self,
        source_audio=None,
        clean_codes=None,
        source_sample_rate=None,
        code_lengths=None,
        valid_lengths=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        labels=None,
        **_unused,
    ):
        if inputs_embeds is not None:
            logits, _ = self.forward_audio_logits(inputs_embeds, attention_mask, position_ids)
            return logits

        packed = self.pack_training_batch(
            source_audio,
            clean_codes,
            source_sample_rate,
            code_lengths=code_lengths,
            valid_lengths=valid_lengths,
        )
        embeds = torch.nan_to_num(packed.inputs_embeds)
        outputs = self.llama(
            inputs_embeds=embeds,
            attention_mask=packed.attention_mask,
            position_ids=packed.position_ids,
            labels=packed.labels,
            use_cache=False,
            return_dict=True,
        )
        logits = torch.nan_to_num(outputs.logits, nan=0.0, posinf=50.0, neginf=-50.0)
        loss = outputs.loss
        if loss is None:
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                packed.labels[:, 1:].reshape(-1),
                ignore_index=IGNORE_ID,
            )
        diagnostics = self._ntp_diagnostics(logits, packed.labels)
        return loss, diagnostics

    def _ntp_diagnostics(self, logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
        shift_logits = logits[:, :-1].float()
        shift_labels = labels[:, 1:]
        valid = shift_labels.ne(IGNORE_ID)
        per_sample_loss: list[float] = []
        with torch.no_grad():
            for sample_logits, sample_labels, sample_mask in zip(shift_logits, shift_labels, valid):
                if not bool(sample_mask.any()):
                    per_sample_loss.append(float("nan"))
                    continue
                per_sample_loss.append(
                    float(
                        F.cross_entropy(sample_logits[sample_mask], sample_labels[sample_mask]).detach().cpu()
                    )
                )
            selected = shift_logits[valid]
            selected_labels = shift_labels[valid]
            if selected.numel() == 0:
                return {
                    "token_acc": 0.0,
                    "top5_acc": 0.0,
                    "prediction_mode_fraction": 0.0,
                    "prediction_entropy": float("nan"),
                    "masked_tokens": 0.0,
                    "ntp_tokens": 0.0,
                    "perplexity": float("nan"),
                    "nonfinite_logits": 0.0,
                    "sequence_length": float(logits.shape[1]),
                    "per_sample_loss": per_sample_loss,
                }
            pred = selected.argmax(-1)
            counts = torch.bincount(pred, minlength=self.vocab_size)
            entropy = -(selected.softmax(-1) * selected.log_softmax(-1)).sum(-1).mean()
            nll = F.cross_entropy(selected, selected_labels)
            k = min(5, selected.shape[-1])
            return {
                "token_acc": float(pred.eq(selected_labels).float().mean().cpu()),
                "top5_acc": float(selected.topk(k, -1).indices.eq(selected_labels[:, None]).any(-1).float().mean().cpu()),
                "prediction_mode_fraction": float((counts.max() / max(1, pred.numel())).cpu()),
                "prediction_entropy": float(entropy.cpu()),
                "masked_tokens": float(selected_labels.numel()),
                "ntp_tokens": float(selected_labels.numel()),
                "perplexity": float(torch.exp(nll.clamp(max=20.0)).cpu()),
                "nonfinite_logits": float((~torch.isfinite(selected)).any(dim=-1).float().mean().cpu()),
                "sequence_length": float(logits.shape[1]),
                "per_sample_loss": per_sample_loss,
            }

    def trim_generated_tokens(
        self,
        tokens: torch.Tensor,
        *,
        max_tokens: int | None = None,
    ) -> torch.Tensor:
        """Keep audio codes before the first EOS and drop special ids."""
        tokens = tokens.reshape(-1).long()
        eos_positions = torch.nonzero(tokens == int(self.eos_token_id), as_tuple=False)
        if eos_positions.numel():
            tokens = tokens[: int(eos_positions[0, 0])]
        tokens = tokens[(tokens >= 0) & (tokens < int(self.audio_codebook_size))]
        if max_tokens is not None:
            tokens = tokens[: int(max_tokens)]
        return tokens

    @torch.no_grad()
    def generate_codes(
        self,
        condition_embeds: torch.Tensor,
        *,
        condition_mask: torch.BoolTensor | None = None,
        max_new_tokens: int,
        temperature: float = 0.0,
        max_audio_tokens: int | None = None,
    ) -> tuple[torch.LongTensor, torch.LongTensor]:
        """Greedy (or sampled) cached decoding from a condition prefix.

        Returns ``(codes, lengths)``. ``codes`` is left-aligned ``[B, L]`` audio
        ids padded with 0; ``lengths`` is the unpadded count per row.
        """
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
        self.eval()
        packed = self.pack_prefix(condition_embeds, condition_mask=condition_mask)
        batch_size = int(condition_embeds.shape[0])
        attention = packed.attention_mask
        positions = packed.position_ids
        inputs = packed.inputs_embeds
        past = None
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        generated: list[torch.Tensor] = []

        for _ in range(int(max_new_tokens)):
            logits, past = self.forward_audio_logits(
                inputs,
                attention,
                positions if past is None else positions[:, -1:],
                past_key_values=past,
                use_cache=True,
            )
            step_logits = logits[:, -1].float()
            if temperature is None or float(temperature) <= 0:
                next_ids = step_logits.argmax(dim=-1)
            else:
                probs = torch.softmax(step_logits / float(temperature), dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)
            next_ids = torch.where(finished, torch.full_like(next_ids, self.eos_token_id), next_ids)
            generated.append(next_ids)
            finished = finished | next_ids.eq(self.eos_token_id)
            if bool(finished.all()):
                break
            inputs = self._embed_ids(next_ids.unsqueeze(1))
            keep = (~finished).unsqueeze(1)
            attention = torch.cat([attention, keep], dim=1)
            positions = _position_ids_from_attention(attention)

        if not generated:
            empty = torch.zeros((batch_size, 0), dtype=torch.long, device=self.device)
            lengths = torch.zeros(batch_size, dtype=torch.long, device=self.device)
            return empty, lengths

        stacked = torch.stack(generated, dim=1)
        rows: list[torch.Tensor] = []
        max_len = 0
        for row in stacked:
            trimmed = self.trim_generated_tokens(row, max_tokens=max_audio_tokens)
            rows.append(trimmed)
            max_len = max(max_len, int(trimmed.numel()))
        lengths = torch.tensor([int(row.numel()) for row in rows], dtype=torch.long, device=self.device)
        if max_len == 0:
            empty = torch.zeros((batch_size, 0), dtype=torch.long, device=self.device)
            return empty, lengths
        padded = stacked.new_zeros((batch_size, max_len))
        for index, row in enumerate(rows):
            if row.numel():
                padded[index, : row.numel()] = row
        return padded, lengths
