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
MASK_TOKEN = "<|mask|>"


def _patch_transformers_generation_config_update() -> None:
    """Allow old custom GenerationConfig.validate(self, is_init=False) on Transformers 5.x."""
    try:
        from transformers.generation.configuration_utils import GenerationConfig
    except Exception:
        return
    if getattr(GenerationConfig.update, "_dream_gsr_compat", False):
        return

    original_update = GenerationConfig.update

    def compat_update(self, defaults_only=False, allow_custom_entries=False, **kwargs):
        try:
            return original_update(
                self,
                defaults_only=defaults_only,
                allow_custom_entries=allow_custom_entries,
                **kwargs,
            )
        except TypeError as exc:
            if "user_set_attributes" not in str(exc):
                raise
            to_remove = []
            for key, value in kwargs.items():
                if allow_custom_entries and not hasattr(self, key):
                    setattr(self, key, value)
                    to_remove.append(key)
                elif hasattr(self, key):
                    if not defaults_only or getattr(self, key) is None:
                        setattr(self, key, value)
                        to_remove.append(key)
            self.validate()
            return {key: value for key, value in kwargs.items() if key not in to_remove}

    compat_update._dream_gsr_compat = True
    GenerationConfig.update = compat_update


def _patch_transformers_rope_default() -> None:
    """Dream remote code expects ROPE_INIT_FUNCTIONS['default'] on older Transformers."""
    try:
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    except Exception:
        return
    if "default" in ROPE_INIT_FUNCTIONS:
        return

    def _compute_default_rope_parameters(config=None, device=None, seq_len=None, **rope_kwargs):
        if config is not None:
            base = getattr(config, "rope_theta", 10000.0)
            head_dim = getattr(config, "head_dim", None)
            if head_dim is None:
                head_dim = getattr(config, "hidden_size") // getattr(config, "num_attention_heads")
            partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
            dim = int(head_dim * partial_rotary_factor)
        else:
            base = rope_kwargs.get("base", 10000.0)
            dim = rope_kwargs["dim"]
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64, device=device).float() / dim)
        )
        return inv_freq, 1.0

    ROPE_INIT_FUNCTIONS["default"] = _compute_default_rope_parameters


CUSTOM_SPECIAL_TOKENS = [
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
    MASK_TOKEN,
]


@dataclass
class PackedBatch:
    inputs_embeds: torch.Tensor
    attention_mask: torch.BoolTensor
    position_ids: torch.LongTensor
    labels: torch.LongTensor
    target_mask: torch.BoolTensor


def shift_logits_for_next_token(logits: torch.Tensor) -> torch.Tensor:
    """Align Dream logits so position i-1 predicts the token at position i."""
    if logits.dim() != 3:
        raise ValueError(f"Expected logits shaped [B, L, V], got {tuple(logits.shape)}")
    if logits.shape[1] <= 1:
        return logits
    return torch.cat([logits[:, :1], logits[:, :-1]], dim=1)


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
        whisper_path: str | None = None,
        whisper_sample_rate: int = 16000,
        audio_codebook_size: int = 4096,
        condition_mode: str = "mel_wavlm",
        semantic_backbone: str = "wavlm",
        fusion_mode: str = "gated_mlp",
        condition_time_mode: str = "target",
        condition_rate_hz: float = 50.0,
        fusion_hidden_size: int = 1024,
        fusion_num_layers: int = 2,
        fusion_num_heads: int = 8,
        fusion_ffn_size: int = 4096,
        condition_dropout: float = 0.0,
        wavlm_layer_weighting: bool = False,
        wavlm_layer_weighting_init: str = "uniform",
        whisper_layer_weighting: bool = False,
        whisper_layer_weighting_init: str = "uniform",
        sample_rate: int = 24000,
        mel_n_fft: int = 1024,
        mel_hop_length: int = 320,
        mel_n_mels: int = 128,
        torch_dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code: bool = True,
    ):
        super().__init__()

        _patch_transformers_rope_default()
        _patch_transformers_generation_config_update()

        self.tokenizer = AutoTokenizer.from_pretrained(
            dream_path,
            trust_remote_code=trust_remote_code,
        )
        # Preserve the pretrained text vocabulary boundary before adding any
        # Dream-GSR audio/special tokens. ASR labels and logits stay strictly
        # inside this original vocabulary.
        self.text_vocab_size = len(self.tokenizer)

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

        self.register_buffer(
            "audio_token_ids",
            torch.tensor(
                [self.tokenizer.convert_tokens_to_ids(f"<|audio_{i}|>") for i in range(audio_codebook_size)],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.mask_token_id = self._get_or_add_mask_token()
        self.register_buffer(
            "custom_token_ids",
            torch.tensor(
                [self.tokenizer.convert_tokens_to_ids(token) for token in CUSTOM_SPECIAL_TOKENS],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.audio_input_embeddings = nn.Embedding(audio_codebook_size, dream_hidden_size).to(
            dtype=self.dream_embed_dtype
        )
        self.custom_input_embeddings = nn.Embedding(len(CUSTOM_SPECIAL_TOKENS), dream_hidden_size).to(
            dtype=self.dream_embed_dtype
        )
        self._init_adapter_input_embeddings()
        self.audio_output_head = nn.Linear(
            dream_hidden_size,
            audio_codebook_size,
            bias=False,
        ).to(dtype=self.dream_embed_dtype)

    def _add_audio_tokens(self):
        special_tokens = CUSTOM_SPECIAL_TOKENS[:-1]

        audio_tokens = [f"<|audio_{i}|>" for i in range(self.audio_codebook_size)]

        self.tokenizer.add_tokens(special_tokens, special_tokens=True)
        self.tokenizer.add_tokens(audio_tokens, special_tokens=False)

        if self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    def _get_or_add_mask_token(self) -> int:
        if getattr(self.tokenizer, "mask_token_id", None) is not None:
            return self.tokenizer.mask_token_id

        if MASK_TOKEN not in self.tokenizer.get_vocab():
            self.tokenizer.add_special_tokens({"mask_token": MASK_TOKEN})
            self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)

        return self.tokenizer.convert_tokens_to_ids(MASK_TOKEN)

    def _init_adapter_input_embeddings(self) -> None:
        base_embeddings = self.model.get_input_embeddings()
        with torch.no_grad():
            audio_ids = self.audio_token_ids.to(base_embeddings.weight.device)
            custom_ids = self.custom_token_ids.to(base_embeddings.weight.device)
            self.audio_input_embeddings.weight.copy_(
                base_embeddings(audio_ids).to(
                    device=self.audio_input_embeddings.weight.device,
                    dtype=self.audio_input_embeddings.weight.dtype,
                )
            )
            self.custom_input_embeddings.weight.copy_(
                base_embeddings(custom_ids).to(
                    device=self.custom_input_embeddings.weight.device,
                    dtype=self.custom_input_embeddings.weight.dtype,
                )
            )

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
        codes = codes.to(dtype=torch.long)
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
        ids = ids.to(device=self.device, dtype=torch.long)
        embeds = self.model.get_input_embeddings()(ids)
        audio_indices = self._compact_token_indices(ids, self.audio_token_ids)
        custom_indices = self._compact_token_indices(ids, self.custom_token_ids)

        replace_mask = (audio_indices >= 0) | (custom_indices >= 0)
        if replace_mask.any():
            embeds = embeds.clone()
            audio_mask = audio_indices >= 0
            if audio_mask.any():
                audio_embeds = self.audio_input_embeddings(audio_indices[audio_mask])
                embeds[audio_mask] = audio_embeds.to(dtype=embeds.dtype)
            custom_mask = custom_indices >= 0
            if custom_mask.any():
                custom_embeds = self.custom_input_embeddings(custom_indices[custom_mask])
                embeds[custom_mask] = custom_embeds.to(dtype=embeds.dtype)
        return embeds

    def _compact_token_indices(self, ids: torch.LongTensor, token_ids: torch.LongTensor) -> torch.LongTensor:
        if ids.numel() == 0:
            return torch.empty_like(ids)
        token_ids = token_ids.to(device=ids.device, dtype=torch.long)
        max_id = int(max(token_ids.max().item(), ids.max().item())) + 1
        inv = torch.full((max_id,), -1, dtype=torch.long, device=ids.device)
        inv[token_ids] = torch.arange(token_ids.numel(), dtype=torch.long, device=ids.device)
        return inv[ids]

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
        input_ids = encoded["input_ids"].to(device=device, dtype=torch.long)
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

    def text_logits_from_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output_head = self.model.get_output_embeddings()
        if output_head is None:
            raise RuntimeError("Dream model does not expose a text output head for ASR training")
        weight = getattr(output_head, "weight", None)
        if weight is not None:
            hidden_states = hidden_states.to(device=weight.device, dtype=weight.dtype)
        logits = output_head(hidden_states)
        if logits.shape[-1] < self.text_vocab_size:
            raise RuntimeError(
                f"Dream text output vocabulary {logits.shape[-1]} is smaller than "
                f"the original tokenizer vocabulary {self.text_vocab_size}"
            )
        return logits[..., : self.text_vocab_size]

    def forward_hidden_states(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.BoolTensor,
        position_ids: torch.LongTensor,
    ) -> tuple[torch.Tensor, object]:
        if attention_mask.dim() == 2:
            # Match Dream's own padded generation path: padded tokens are
            # excluded as both queries and keys.
            valid = attention_mask.to(dtype=torch.bool)
            attention_mask = valid[:, None, :, None] & valid[:, None, None, :]

        out = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            return_dict=True,
        )
        return self._last_hidden_state(out), out

    def forward_audio_logits(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.BoolTensor,
        position_ids: torch.LongTensor,
    ) -> tuple[torch.Tensor, object]:
        hidden_states, out = self.forward_hidden_states(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        return self.audio_logits_from_hidden(hidden_states), out

    def forward_text_logits(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.BoolTensor,
        position_ids: torch.LongTensor,
    ) -> tuple[torch.Tensor, object]:
        hidden_states, out = self.forward_hidden_states(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        return self.text_logits_from_hidden(hidden_states), out

    def encode_condition(
        self,
        source_audio: torch.Tensor,
        sample_rate: int,
        target_len: int,
        valid_lengths: torch.LongTensor | None = None,
        code_lengths: torch.LongTensor | None = None,
    ) -> torch.Tensor:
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
        """
        Encode degraded/source audio into Dream condition prefix embeddings.

        Returns:
            condition_embeds: [B, condition_len, dream_hidden_size]
            condition_mask: [B, condition_len] bool valid mask, or None when fixed-length
        """
        audio = source_audio.to(device=self.device)
        if valid_lengths is None:
            embeds = self.condition_encoder(
                audio,
                sample_rate=sample_rate,
                target_len=target_len,
            )
            embeds = embeds.to(device=self.device, dtype=self.dream_embed_dtype)
            return embeds, None

        if audio.dim() == 3:
            mono = audio.mean(dim=1)
        else:
            mono = audio
        batch_size = mono.shape[0]
        lengths = valid_lengths.to(device=mono.device, dtype=torch.long)
        pieces: list[torch.Tensor] = []
        for index in range(batch_size):
            sample_target = int(code_lengths[index]) if code_lengths is not None else target_len
            piece = self.condition_encoder(
                mono[index : index + 1, : int(lengths[index])],
                sample_rate=sample_rate,
                target_len=max(1, sample_target),
            )
            pieces.append(piece)
        max_len = max(int(piece.shape[1]) for piece in pieces)
        hidden = int(pieces[0].shape[-1])
        embeds = pieces[0].new_zeros(batch_size, max_len, hidden)
        mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=pieces[0].device)
        for index, piece in enumerate(pieces):
            length = int(piece.shape[1])
            embeds[index, :length] = piece[0]
            mask[index, :length] = True
        embeds = embeds.to(device=self.device, dtype=self.dream_embed_dtype)
        return embeds, mask.to(device=self.device)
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
        code_lengths: torch.LongTensor | None = None,
        valid_lengths: torch.LongTensor | None = None,
    ) -> PackedBatch:
        """
        Args:
            source_audio: [B, T] or [B, C, T], degraded/source waveform
            clean_codes: [B, Lt], clean audio WavTokenizer codes
            source_sample_rate: sample rate of source_audio
            prompts: optional text restoration instructions
            mask_ratio: masking ratio for clean target tokens
            mask_pattern: random, span, or mixed
            code_lengths: optional [B] valid target code counts
            valid_lengths: optional [B] valid waveform sample counts

        Returns:
            inputs_embeds / labels for masked-token prediction
        """
        assert clean_codes.dim() == 2

        B, Lt = clean_codes.shape
        if code_lengths is not None:
            code_lengths = code_lengths.to(device=self.device, dtype=torch.long)
            code_lengths = torch.clamp(code_lengths, min=1, max=Lt)

        condition_embeds, condition_mask = self._encode_condition_with_mask(
            source_audio,
            sample_rate=source_sample_rate,
            target_len=Lt,
            valid_lengths=valid_lengths,
            code_lengths=code_lengths,
        )
        if condition_embeds.shape[0] != B:
            raise ValueError(
                f"Batch mismatch between source_audio ({condition_embeds.shape[0]}) and clean_codes ({B})"
            )
        Ls = condition_embeds.shape[1]
        if condition_mask is None:
            condition_mask = torch.ones((B, Ls), dtype=torch.bool, device=self.device)
        elif condition_mask.shape != (B, Ls):
            raise ValueError(
                f"condition_mask shape {tuple(condition_mask.shape)} != {(B, Ls)}"
            )

        clean_codes = clean_codes.to(device=self.device, dtype=torch.long)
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
            lengths=code_lengths,
        )
        if code_lengths is not None:
            token_valid = torch.arange(Lt, device=self.device).unsqueeze(0) < code_lengths.unsqueeze(1)
            target_mask = target_mask & token_valid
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
        label_span = labels[:, tgt_offset:tgt_offset + Lt]
        label_span[target_mask] = clean_codes[target_mask]
        target_mask_full[:, tgt_offset:tgt_offset + Lt] = target_mask

        ones = torch.ones((B, 1), dtype=torch.bool, device=self.device)
        if code_lengths is None:
            target_attention = torch.ones((B, Lt), dtype=torch.bool, device=self.device)
        else:
            target_attention = torch.arange(Lt, device=self.device).unsqueeze(0) < code_lengths.unsqueeze(1)
        attention_mask = torch.cat(
            [
                ones.expand(B, task.shape[1]),
                ones.expand(B, text_start.shape[1]),
                prompt_attention,
                ones.expand(B, text_end.shape[1]),
                ones.expand(B, cond_start.shape[1]),
                condition_mask,
                ones.expand(B, cond_end.shape[1]),
                ones.expand(B, tgt_start.shape[1]),
                target_attention,
                ones.expand(B, tgt_end.shape[1]),
            ],
            dim=1,
        )
        # Padding appears inside the packed sequence between the prompt and
        # condition. Do not let it shift the RoPE positions of later tokens.
        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        position_ids.masked_fill_(~attention_mask, 1)

        return PackedBatch(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            target_mask=target_mask_full,
        )

    def _asr_condition_lengths(
        self,
        source_audio: torch.Tensor,
        source_sample_rate: int,
        valid_lengths: torch.LongTensor | None,
    ) -> torch.LongTensor:
        if valid_lengths is None:
            lengths = torch.full(
                (source_audio.shape[0],),
                int(source_audio.shape[-1]),
                dtype=torch.long,
                device=self.device,
            )
        else:
            lengths = valid_lengths.to(device=self.device, dtype=torch.long)
        rate_hz = float(getattr(self.condition_encoder, "condition_rate_hz", 50.0))
        condition_lengths = torch.ceil(lengths.float() * rate_hz / float(source_sample_rate)).long()
        return torch.clamp(condition_lengths, min=1)

    def pack_asr_training_batch(
        self,
        source_audio: torch.Tensor,
        transcripts: list[str] | tuple[str, ...],
        source_sample_rate: int,
        prompts: list[str] | tuple[str, ...] | None = None,
        mask_ratio: float = 1.0,
        mask_pattern: str = "random",
        span_mask_min: int = 1,
        span_mask_max: int = 10,
        valid_lengths: torch.LongTensor | None = None,
    ) -> PackedBatch:
        """Pack audio-conditioned masked transcript prediction without a task token."""
        if source_audio.dim() not in {2, 3}:
            raise ValueError(
                f"Expected ASR source_audio [B,T] or [B,C,T], got {tuple(source_audio.shape)}"
            )
        batch_size = int(source_audio.shape[0])
        if len(transcripts) != batch_size:
            raise ValueError(f"Expected {batch_size} ASR transcripts, got {len(transcripts)}")
        if not 0.0 < float(mask_ratio) <= 1.0:
            raise ValueError("ASR mask_ratio must be in (0, 1]")

        encoded = self.tokenizer(
            list(transcripts),
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
        target_ids = encoded["input_ids"].to(device=self.device, dtype=torch.long)
        target_attention = encoded["attention_mask"].to(device=self.device, dtype=torch.bool)
        target_lengths = target_attention.sum(dim=1).long()
        if (target_lengths <= 0).any():
            empty = (target_lengths <= 0).nonzero(as_tuple=False).view(-1).cpu().tolist()
            raise ValueError(f"Empty ASR transcript after tokenization at batch indices {empty}")
        valid_target_ids = target_ids[target_attention]
        if valid_target_ids.min() < 0 or valid_target_ids.max() >= self.text_vocab_size:
            bad = valid_target_ids[
                (valid_target_ids < 0) | (valid_target_ids >= self.text_vocab_size)
            ][:10].detach().cpu().tolist()
            raise ValueError(
                f"ASR transcript produced ids outside original text vocabulary "
                f"[0, {self.text_vocab_size}): {bad}"
            )

        condition_lengths = self._asr_condition_lengths(
            source_audio,
            source_sample_rate=source_sample_rate,
            valid_lengths=valid_lengths,
        )
        condition_embeds, condition_mask = self._encode_condition_with_mask(
            source_audio,
            sample_rate=source_sample_rate,
            target_len=int(condition_lengths.max().item()),
            valid_lengths=valid_lengths,
            code_lengths=condition_lengths,
        )
        condition_len = int(condition_embeds.shape[1])
        if condition_mask is None:
            condition_mask = torch.ones(
                (batch_size, condition_len), dtype=torch.bool, device=self.device
            )

        text_start = self._special_embeds(TEXT_START, batch_size, self.device)
        prompt_embeds, prompt_attention = self._prompt_embeds(prompts, batch_size, self.device)
        text_end = self._special_embeds(TEXT_END, batch_size, self.device)
        cond_start = self._special_embeds(COND_START, batch_size, self.device)
        cond_end = self._special_embeds(COND_END, batch_size, self.device)
        target_start = self._special_embeds(TEXT_START, batch_size, self.device)
        target_end = self._special_embeds(TEXT_END, batch_size, self.device)

        target_mask = sample_token_mask(
            batch_size=batch_size,
            length=target_ids.shape[1],
            mask_ratio=float(mask_ratio),
            pattern=mask_pattern,
            span_min=span_mask_min,
            span_max=span_mask_max,
            device=self.device,
            lengths=target_lengths,
        )
        target_mask &= target_attention
        corrupted_target = target_ids.clone()
        corrupted_target[target_mask] = self.mask_token_id
        target_embeds = self._embed_ids(corrupted_target)

        inputs_embeds = torch.cat(
            [
                text_start,
                prompt_embeds,
                text_end,
                cond_start,
                condition_embeds,
                cond_end,
                target_start,
                target_embeds,
                target_end,
            ],
            dim=1,
        )
        labels = torch.full(
            (batch_size, inputs_embeds.shape[1]),
            -100,
            dtype=torch.long,
            device=self.device,
        )
        target_mask_full = torch.zeros_like(labels, dtype=torch.bool)
        target_offset = (
            text_start.shape[1]
            + prompt_embeds.shape[1]
            + text_end.shape[1]
            + cond_start.shape[1]
            + condition_len
            + cond_end.shape[1]
            + target_start.shape[1]
        )
        label_span = labels[:, target_offset : target_offset + target_ids.shape[1]]
        label_span[target_mask] = target_ids[target_mask]
        target_mask_full[:, target_offset : target_offset + target_ids.shape[1]] = target_mask

        ones = torch.ones((batch_size, 1), dtype=torch.bool, device=self.device)
        attention_mask = torch.cat(
            [
                ones.expand(batch_size, text_start.shape[1]),
                prompt_attention,
                ones.expand(batch_size, text_end.shape[1]),
                ones.expand(batch_size, cond_start.shape[1]),
                condition_mask,
                ones.expand(batch_size, cond_end.shape[1]),
                ones.expand(batch_size, target_start.shape[1]),
                target_attention,
                ones.expand(batch_size, target_end.shape[1]),
            ],
            dim=1,
        )
        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        position_ids.masked_fill_(~attention_mask, 1)
        return PackedBatch(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            target_mask=target_mask_full,
        )

    def forward(
        self,
        source_audio: torch.Tensor | None = None,
        clean_codes: torch.LongTensor | None = None,
        source_sample_rate: int | None = None,
        prompts: list[str] | tuple[str, ...] | None = None,
        mask_ratio: float = 0.5,
        mask_pattern: str = "mixed",
        span_mask_min: int = 5,
        span_mask_max: int = 50,
        code_lengths: torch.LongTensor | None = None,
        valid_lengths: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.BoolTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        task: str = "se",
        transcripts: list[str] | tuple[str, ...] | None = None,
        asr_mask_ratio: float = 1.0,
        se_batch: dict | None = None,
        asr_batch: dict | None = None,
    ):
        if inputs_embeds is not None:
            if attention_mask is None or position_ids is None:
                raise ValueError("attention_mask and position_ids are required with inputs_embeds")
            return self.forward_audio_logits(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        if task == "asr":
            if source_audio is None or transcripts is None or source_sample_rate is None:
                raise ValueError(
                    "source_audio, transcripts, and source_sample_rate are required for ASR loss"
                )
            return self.forward_asr_loss(
                source_audio=source_audio,
                transcripts=transcripts,
                source_sample_rate=source_sample_rate,
                prompts=prompts,
                mask_ratio=asr_mask_ratio,
                valid_lengths=valid_lengths,
            )
        if task == "mixed":
            return self.forward_mixed_loss(se_batch=se_batch, asr_batch=asr_batch)
        if task != "se":
            raise ValueError(f"Unknown training task: {task!r}")
        if source_audio is None or clean_codes is None or source_sample_rate is None:
            raise ValueError("source_audio, clean_codes, and source_sample_rate are required for forward_loss")
        return self.forward_loss(
            source_audio=source_audio,
            clean_codes=clean_codes,
            source_sample_rate=source_sample_rate,
            prompts=prompts,
            mask_ratio=mask_ratio,
            mask_pattern=mask_pattern,
            span_mask_min=span_mask_min,
            span_mask_max=span_mask_max,
            code_lengths=code_lengths,
            valid_lengths=valid_lengths,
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
        code_lengths: torch.LongTensor | None = None,
        valid_lengths: torch.LongTensor | None = None,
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
            code_lengths=code_lengths,
            valid_lengths=valid_lengths,
        )

        audio_logits, _ = self.forward_audio_logits(
            inputs_embeds=torch.nan_to_num(packed.inputs_embeds, nan=0.0, posinf=1.0, neginf=-1.0),
            attention_mask=packed.attention_mask,
            position_ids=packed.position_ids,
        )
        nonfinite_count = int((~torch.isfinite(audio_logits)).sum().detach().cpu())
        audio_logits = torch.nan_to_num(audio_logits, nan=0.0, posinf=50.0, neginf=-50.0)
        aligned_logits = shift_logits_for_next_token(audio_logits)
        loss = torch.nn.functional.cross_entropy(
            aligned_logits.float().reshape(-1, aligned_logits.shape[-1]),
            packed.labels.reshape(-1),
            ignore_index=-100,
        )
        # With full-mask training, some ranks may see no clean audio tokens in
        # the corrupted target, so the input audio embedding table gets no grad
        # on that rank. Keep DDP's reducer graph consistent without changing
        # the loss value.
        loss = loss + self.audio_input_embeddings.weight.sum() * 0.0

        with torch.no_grad():
            per_sample_loss = torch.stack([
                torch.nn.functional.cross_entropy(
                    sample_logits[sample_mask].float(),
                    sample_labels[sample_mask],
                )
                for sample_logits, sample_labels, sample_mask in zip(
                    aligned_logits, packed.labels, packed.target_mask
                )
            ])
            masked_logits = aligned_logits[packed.target_mask].float()
            masked_labels = packed.labels[packed.target_mask]
            predictions = masked_logits.argmax(dim=-1)
            token_acc = predictions.eq(masked_labels).float().mean()
            top5_acc = (
                masked_logits.topk(min(5, masked_logits.shape[-1]), dim=-1).indices
                .eq(masked_labels.unsqueeze(-1))
                .any(dim=-1)
                .float()
                .mean()
            )
            prediction_counts = torch.bincount(predictions, minlength=self.audio_codebook_size)
            prediction_mode_fraction = prediction_counts.max().float() / max(1, predictions.numel())

        diagnostics = {
            "token_acc": float(token_acc.cpu()),
            "top5_acc": float(top5_acc.cpu()),
            "prediction_mode_fraction": float(prediction_mode_fraction.cpu()),
            "masked_tokens": float(masked_labels.numel()),
            "nonfinite_logits": float(nonfinite_count),
            "per_sample_loss": per_sample_loss.detach().float().cpu().tolist(),
        }
        return loss, diagnostics

    def forward_mixed_loss(
        self,
        *,
        se_batch: dict | None,
        asr_batch: dict | None,
    ):
        """Compute both task branches inside one DDP-visible forward call."""
        if not se_batch or not asr_batch:
            raise ValueError("Mixed loss requires non-empty se_batch and asr_batch")
        se_count = int(se_batch["source_audio"].shape[0])
        asr_count = int(asr_batch["source_audio"].shape[0])
        if se_count <= 0 or asr_count <= 0:
            raise ValueError("Mixed loss requires at least one sample from each task")

        se_loss, se_diagnostics = self.forward_loss(**se_batch)
        asr_loss, asr_diagnostics = self.forward_asr_loss(**asr_batch)
        total_count = se_count + asr_count
        loss = (se_loss * se_count + asr_loss * asr_count) / total_count

        se_masked = float(se_diagnostics["masked_tokens"])
        asr_masked = float(asr_diagnostics["masked_tokens"])
        total_masked = max(1.0, se_masked + asr_masked)
        diagnostics = {
            "task": "mixed",
            "token_acc": (
                float(se_diagnostics["token_acc"]) * se_masked
                + float(asr_diagnostics["token_acc"]) * asr_masked
            )
            / total_masked,
            "top5_acc": (
                float(se_diagnostics["top5_acc"]) * se_masked
                + float(asr_diagnostics["top5_acc"]) * asr_masked
            )
            / total_masked,
            "prediction_mode_fraction": float(
                se_diagnostics.get("prediction_mode_fraction", 0.0)
            ),
            "masked_tokens": se_masked + asr_masked,
            "nonfinite_logits": float(se_diagnostics["nonfinite_logits"])
            + float(asr_diagnostics["nonfinite_logits"]),
            "per_sample_loss": list(se_diagnostics.get("per_sample_loss", []))
            + list(asr_diagnostics.get("per_sample_loss", [])),
            "se_loss": float(se_loss.detach().float().cpu()),
            "asr_loss": float(asr_loss.detach().float().cpu()),
            "se_token_acc": float(se_diagnostics["token_acc"]),
            "asr_token_acc": float(asr_diagnostics["token_acc"]),
            "se_top5_acc": float(se_diagnostics["top5_acc"]),
            "asr_top5_acc": float(asr_diagnostics["top5_acc"]),
            "se_samples": float(se_count),
            "asr_samples": float(asr_count),
            "asr_fraction": float(asr_count / total_count),
        }
        return loss, diagnostics

    def forward_asr_loss(
        self,
        source_audio: torch.Tensor,
        transcripts: list[str] | tuple[str, ...],
        source_sample_rate: int,
        prompts: list[str] | tuple[str, ...] | None = None,
        mask_ratio: float = 1.0,
        mask_pattern: str = "random",
        span_mask_min: int = 1,
        span_mask_max: int = 10,
        valid_lengths: torch.LongTensor | None = None,
    ):
        packed = self.pack_asr_training_batch(
            source_audio=source_audio,
            transcripts=transcripts,
            source_sample_rate=source_sample_rate,
            prompts=prompts,
            mask_ratio=mask_ratio,
            mask_pattern=mask_pattern,
            span_mask_min=span_mask_min,
            span_mask_max=span_mask_max,
            valid_lengths=valid_lengths,
        )
        text_logits, _ = self.forward_text_logits(
            inputs_embeds=torch.nan_to_num(
                packed.inputs_embeds, nan=0.0, posinf=1.0, neginf=-1.0
            ),
            attention_mask=packed.attention_mask,
            position_ids=packed.position_ids,
        )
        nonfinite_count = int((~torch.isfinite(text_logits)).sum().detach().cpu())
        text_logits = torch.nan_to_num(text_logits, nan=0.0, posinf=50.0, neginf=-50.0)
        aligned_logits = shift_logits_for_next_token(text_logits)

        per_sample_loss = torch.stack(
            [
                torch.nn.functional.cross_entropy(
                    sample_logits[sample_mask].float(),
                    sample_labels[sample_mask],
                )
                for sample_logits, sample_labels, sample_mask in zip(
                    aligned_logits, packed.labels, packed.target_mask
                )
            ]
        )
        loss = per_sample_loss.mean()
        # ASR does not consume audio-token embeddings or the audio head. Keep
        # their reducer graph present for future all-ASR local DDP batches.
        loss = loss + self.audio_input_embeddings.weight.sum() * 0.0
        loss = loss + self.audio_output_head.weight.sum() * 0.0

        with torch.no_grad():
            masked_logits = aligned_logits[packed.target_mask].float()
            masked_labels = packed.labels[packed.target_mask]
            predictions = masked_logits.argmax(dim=-1)
            token_acc = predictions.eq(masked_labels).float().mean()
            top5_acc = (
                masked_logits.topk(min(5, masked_logits.shape[-1]), dim=-1).indices
                .eq(masked_labels.unsqueeze(-1))
                .any(dim=-1)
                .float()
                .mean()
            )

        diagnostics = {
            "task": "asr",
            "token_acc": float(token_acc.cpu()),
            "top5_acc": float(top5_acc.cpu()),
            "masked_tokens": float(masked_labels.numel()),
            "nonfinite_logits": float(nonfinite_count),
            "text_vocab_size": float(self.text_vocab_size),
            "per_sample_loss": per_sample_loss.detach().float().cpu().tolist(),
        }
        return loss, diagnostics
