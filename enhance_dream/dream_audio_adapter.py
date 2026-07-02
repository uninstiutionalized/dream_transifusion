# enhance_dream/dream_audio_adapter.py

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from enhance_dream.condition_encoder import FusionConditionEncoder
from enhance_dream.diffusion_mask import sample_token_mask


AUD_START = "<|begin_of_audio|>"
AUD_END = "<|end_of_audio|>"
AUD_TAG = "<|audio|>"
SRC_START = "<|begin_of_degraded_audio|>"
SRC_END = "<|end_of_degraded_audio|>"
COND_START = "<|begin_of_condition|>"
COND_END = "<|end_of_condition|>"
TEXT_START = "<|begin_of_instruction|>"
TEXT_END = "<|end_of_instruction|>"
TGT_START = "<|begin_of_clean_audio|>"
TGT_END = "<|end_of_clean_audio|>"
TASK_RESTORE = "<|task_restore|>"


@dataclass
class PackedBatch:
    inputs_embeds: torch.Tensor
    attention_mask: torch.BoolTensor
    position_ids: torch.LongTensor
    labels: torch.LongTensor
    target_mask: torch.BoolTensor


class DreamAudioEnhancer(nn.Module):
    """
    Dream audio enhancement adapter.

    Stage-1 multicondition route:
    - degraded/source audio is encoded by a fusion condition encoder
    - default condition = continuous log-Mel acoustic stream + frozen WavLM semantic stream
    - clean target audio tokens are partially masked
    - loss is only computed on masked clean target token positions
    """

    def __init__(
        self,
        dream_path: str,
        wavlm_path: str = "microsoft/wavlm-base-plus",
        wavlm_sample_rate: int = 16000,
        audio_codebook_size: int = 4096,
        condition_mode: str = "mel_wavlm",
        semantic_backbone: str = "wavlm",
        fusion_mode: str = "gated_mlp",
        sample_rate: int = 24000,
        mel_n_fft: int = 1024,
        mel_hop_length: int = 320,
        mel_n_mels: int = 128,
        torch_dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code: bool = True,
    ):
        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained(
            dream_path,
            trust_remote_code=trust_remote_code,
        )

        self.model = AutoModel.from_pretrained(
            dream_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )

        self.audio_codebook_size = audio_codebook_size
        self._add_audio_tokens()
        self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)

        dream_hidden_size = self.model.get_input_embeddings().embedding_dim
        self.condition_encoder = FusionConditionEncoder(
            hidden_size=dream_hidden_size,
            condition_mode=condition_mode,
            semantic_backbone=semantic_backbone,
            fusion_mode=fusion_mode,
            sample_rate=sample_rate,
            mel_n_fft=mel_n_fft,
            mel_hop_length=mel_hop_length,
            mel_n_mels=mel_n_mels,
            wavlm_path=wavlm_path,
            wavlm_sample_rate=wavlm_sample_rate,
        )

        self.audio_token_ids = torch.tensor(
            [self.tokenizer.convert_tokens_to_ids(f"<|audio_{i}|>") for i in range(audio_codebook_size)],
            dtype=torch.long,
        )
        self.audio_output_head = nn.Linear(
            dream_hidden_size,
            audio_codebook_size,
            bias=False,
        ).to(dtype=self.dream_embed_dtype)

        self.mask_token_id = self._get_or_add_mask_token()

    def _add_audio_tokens(self):
        special_tokens = [
            AUD_START,
            AUD_END,
            AUD_TAG,
            SRC_START,
            SRC_END,
            COND_START,
            COND_END,
            TEXT_START,
            TEXT_END,
            TGT_START,
            TGT_END,
            TASK_RESTORE,
        ]

        audio_tokens = [f"<|audio_{i}|>" for i in range(self.audio_codebook_size)]

        self.tokenizer.add_tokens(special_tokens, special_tokens=True)
        self.tokenizer.add_tokens(audio_tokens, special_tokens=False)

        if self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    def _get_or_add_mask_token(self) -> int:
        if getattr(self.tokenizer, "mask_token_id", None) is not None:
            return self.tokenizer.mask_token_id

        if "<|mask|>" not in self.tokenizer.get_vocab():
            self.tokenizer.add_special_tokens({"mask_token": "<|mask|>"})
            self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)

        return self.tokenizer.convert_tokens_to_ids("<|mask|>")

    @property
    def device(self):
        return next(self.model.parameters()).device

    @property
    def dream_embed_dtype(self):
        return self.model.get_input_embeddings().weight.dtype

    def audio_codes_to_lm_ids(self, codes: torch.LongTensor) -> torch.LongTensor:
        """
        Args:
            codes: [B, L], values in [0, audio_codebook_size)

        Returns:
            lm_ids: [B, L], ids in Dream tokenizer vocabulary
        """
        codes = codes.to(torch.long)
        if codes.min() < 0 or codes.max() >= self.audio_codebook_size:
            raise ValueError(
                f"Audio code out of range: min={codes.min().item()}, max={codes.max().item()}"
            )

        table = self.audio_token_ids.to(codes.device)
        return table[codes]

    def lm_ids_to_audio_codes(self, lm_ids: torch.LongTensor) -> torch.LongTensor:
        """Convert predicted <|audio_i|> token ids back to WavTokenizer code ids."""
        audio_ids = self.audio_token_ids.to(lm_ids.device)
        max_id = int(max(audio_ids.max().item(), lm_ids.max().item())) + 1

        inv = torch.full((max_id,), -1, dtype=torch.long, device=lm_ids.device)
        inv[audio_ids] = torch.arange(self.audio_codebook_size, device=lm_ids.device)

        codes = inv[lm_ids]
        if (codes < 0).any():
            bad = lm_ids[codes < 0][:10].detach().cpu().tolist()
            raise ValueError(f"Predicted non-audio token inside audio span: {bad}")

        return codes

    def _ids(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _embed_ids(self, ids: torch.LongTensor) -> torch.Tensor:
        return self.model.get_input_embeddings()(ids)

    def _special_embeds(self, text: str, batch_size: int, device: torch.device) -> torch.Tensor:
        ids = torch.tensor(self._ids(text), dtype=torch.long, device=device)
        ids = ids.unsqueeze(0).expand(batch_size, -1)
        return self._embed_ids(ids)

    def _prompt_embeds(
        self,
        prompts: list[str] | tuple[str, ...] | None,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.BoolTensor]:
        if prompts is None:
            prompts = [""] * batch_size
        if len(prompts) != batch_size:
            raise ValueError(f"Expected {batch_size} prompts, got {len(prompts)}")

        encoded = self.tokenizer(
            list(prompts),
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device=device, dtype=torch.bool)
        return self._embed_ids(input_ids), attention_mask

    def _last_hidden_state(self, model_output) -> torch.Tensor:
        hidden_states = getattr(model_output, "hidden_states", None)
        if hidden_states is not None:
            return hidden_states[-1]

        last_hidden_state = getattr(model_output, "last_hidden_state", None)
        if last_hidden_state is not None:
            return last_hidden_state

        raise RuntimeError(
            "Dream model did not return hidden states. "
            "The separate audio prediction head requires output_hidden_states=True support."
        )

    def audio_logits_from_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.to(
            device=self.audio_output_head.weight.device,
            dtype=self.audio_output_head.weight.dtype,
        )
        return self.audio_output_head(hidden_states)

    def forward_audio_logits(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.BoolTensor,
        position_ids: torch.LongTensor,
    ) -> tuple[torch.Tensor, object]:
        out = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = self._last_hidden_state(out)
        return self.audio_logits_from_hidden(hidden_states), out

    def encode_condition(
        self,
        source_audio: torch.Tensor,
        sample_rate: int,
        target_len: int,
    ) -> torch.Tensor:
        """
        Encode degraded/source audio into Dream condition prefix embeddings.

        Args:
            source_audio: [B, T] or [B, C, T] waveform.
            sample_rate: sample rate of source_audio.
            target_len: clean WavTokenizer target length.

        Returns:
            condition_embeds: [B, target_len, dream_hidden_size]
        """
        condition_embeds = self.condition_encoder(
            source_audio.to(device=self.device),
            sample_rate=sample_rate,
            target_len=target_len,
        )
        return condition_embeds.to(device=self.device, dtype=self.dream_embed_dtype)

    def encode_source_audio(self, source_audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        raise RuntimeError("encode_source_audio was replaced by encode_condition(source_audio, sample_rate, target_len)")

    def pack_training_batch(
        self,
        source_audio: torch.Tensor,
        clean_codes: torch.LongTensor,
        source_sample_rate: int,
        prompts: list[str] | tuple[str, ...] | None = None,
        mask_ratio: float = 0.5,
        mask_pattern: str = "mixed",
        span_mask_min: int = 5,
        span_mask_max: int = 50,
    ) -> PackedBatch:
        """
        Args:
            source_audio: [B, T] or [B, C, T], degraded/source waveform
            clean_codes: [B, Lt], clean audio WavTokenizer codes
            source_sample_rate: sample rate of source_audio
            prompts: optional text restoration instructions
            mask_ratio: masking ratio for clean target tokens
            mask_pattern: random, span, or mixed

        Returns:
            inputs_embeds / labels for masked-token prediction
        """
        assert clean_codes.dim() == 2

        B, Lt = clean_codes.shape

        condition_embeds = self.encode_condition(
            source_audio,
            sample_rate=source_sample_rate,
            target_len=Lt,
        )
        if condition_embeds.shape[0] != B:
            raise ValueError(
                f"Batch mismatch between source_audio ({condition_embeds.shape[0]}) and clean_codes ({B})"
            )
        Ls = condition_embeds.shape[1]

        tgt_lm = self.audio_codes_to_lm_ids(clean_codes)

        task = self._special_embeds(TASK_RESTORE, B, self.device)
        text_start = self._special_embeds(TEXT_START, B, self.device)
        prompt_embeds, prompt_attention = self._prompt_embeds(prompts, B, self.device)
        text_end = self._special_embeds(TEXT_END, B, self.device)
        cond_start = self._special_embeds(COND_START, B, self.device)
        cond_end = self._special_embeds(COND_END, B, self.device)
        tgt_start = self._special_embeds(TGT_START, B, self.device)
        tgt_end = self._special_embeds(TGT_END, B, self.device)

        target_mask = sample_token_mask(
            batch_size=B,
            length=Lt,
            mask_ratio=mask_ratio,
            pattern=mask_pattern,
            span_min=span_mask_min,
            span_max=span_mask_max,
            device=self.device,
        )
        corrupted_tgt = tgt_lm.to(self.device).clone()
        corrupted_tgt[target_mask] = self.mask_token_id
        target_embeds = self._embed_ids(corrupted_tgt)

        inputs_embeds = torch.cat(
            [
                task,
                text_start,
                prompt_embeds,
                text_end,
                cond_start,
                condition_embeds,
                cond_end,
                tgt_start,
                target_embeds,
                tgt_end,
            ],
            dim=1,
        )

        labels = torch.full(
            (B, inputs_embeds.shape[1]),
            -100,
            dtype=torch.long,
            device=self.device,
        )
        target_mask_full = torch.zeros(
            (B, inputs_embeds.shape[1]),
            dtype=torch.bool,
            device=self.device,
        )

        tgt_offset = (
            task.shape[1]
            + text_start.shape[1]
            + prompt_embeds.shape[1]
            + text_end.shape[1]
            + cond_start.shape[1]
            + Ls
            + cond_end.shape[1]
            + tgt_start.shape[1]
        )
        target_mask = target_mask.to(self.device)
        clean_codes = clean_codes.to(self.device)
        label_span = labels[:, tgt_offset:tgt_offset + Lt]
        label_span[target_mask] = clean_codes[target_mask]
        target_mask_full[:, tgt_offset:tgt_offset + Lt] = target_mask

        attention_mask = torch.cat(
            [
                torch.ones((B, task.shape[1]), dtype=torch.bool, device=self.device),
                torch.ones((B, text_start.shape[1]), dtype=torch.bool, device=self.device),
                prompt_attention,
                torch.ones((B, text_end.shape[1]), dtype=torch.bool, device=self.device),
                torch.ones((B, cond_start.shape[1] + Ls + cond_end.shape[1] + tgt_start.shape[1] + Lt + tgt_end.shape[1]), dtype=torch.bool, device=self.device),
            ],
            dim=1,
        )
        position_ids = torch.arange(
            inputs_embeds.shape[1],
            device=self.device,
        ).unsqueeze(0).expand(B, -1)

        return PackedBatch(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            target_mask=target_mask_full,
        )


    def forward(
        self,
        source_audio: torch.Tensor,
        clean_codes: torch.LongTensor,
        source_sample_rate: int,
        prompts: list[str] | tuple[str, ...] | None = None,
        mask_ratio: float = 0.5,
        mask_pattern: str = "mixed",
        span_mask_min: int = 5,
        span_mask_max: int = 50,
    ):
        return self.forward_loss(
            source_audio=source_audio,
            clean_codes=clean_codes,
            source_sample_rate=source_sample_rate,
            prompts=prompts,
            mask_ratio=mask_ratio,
            mask_pattern=mask_pattern,
            span_mask_min=span_mask_min,
            span_mask_max=span_mask_max,
        )

    def forward_loss(
        self,
        source_audio: torch.Tensor,
        clean_codes: torch.LongTensor,
        source_sample_rate: int,
        prompts: list[str] | tuple[str, ...] | None = None,
        mask_ratio: float = 0.5,
        mask_pattern: str = "mixed",
        span_mask_min: int = 5,
        span_mask_max: int = 50,
    ):
        packed = self.pack_training_batch(
            source_audio=source_audio,
            clean_codes=clean_codes,
            source_sample_rate=source_sample_rate,
            prompts=prompts,
            mask_ratio=mask_ratio,
            mask_pattern=mask_pattern,
            span_mask_min=span_mask_min,
            span_mask_max=span_mask_max,
        )

        audio_logits, out = self.forward_audio_logits(
            inputs_embeds=packed.inputs_embeds,
            attention_mask=packed.attention_mask,
            position_ids=packed.position_ids,
        )
        loss = torch.nn.functional.cross_entropy(
            audio_logits.float().reshape(-1, audio_logits.shape[-1]),
            packed.labels.reshape(-1),
            ignore_index=-100,
        )

        return loss, out
