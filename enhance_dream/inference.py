# enhance_dream/inference.py
"""Production speech-restoration inference helpers for Dream-GSR.

Batch scripts and eval code should import from this module, not from demos.

High-level API stays ``noisy file → restored wav``. Internally decoding goes
through ``AudioBackend`` (WavTokenizer or S3 + SenSE CFM).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn.functional as F
import torchaudio
import soundfile as sf

from enhance_dream.device import empty_cache, is_oom_error

DecodeStrategy = Literal["legacy", "winner", "reconsider"]
DECODE_STRATEGIES: tuple[str, ...] = ("legacy", "winner", "reconsider")
DEFAULT_WINNER_SEGMENTS = 9

from enhance_dream.audio_backend import (
    AudioBackend,
    WavTokenizerDecoderAdapter,
    WavTokenizerTargetAdapter,
)
from enhance_dream.dream_audio_adapter import (
    DreamAudioEnhancer,
    COND_START,
    COND_END,
    TEXT_START,
    TEXT_END,
    TGT_START,
    TGT_END,
    TASK_RESTORE,
    shift_logits_for_next_token,
)
from online_degrade_pairs.audio_file_dataset import convert_channels, load_audio


def _align_logits(model, audio_logits: torch.Tensor) -> torch.Tensor:
    # Dream (plus) predicts the next token; native audio DLM uses direct-position logits.
    if getattr(model, "is_audio_only", False):
        return audio_logits
    return shift_logits_for_next_token(audio_logits)


def _to_mono_1d(wav: torch.Tensor) -> torch.Tensor:
    if wav.dim() == 1:
        return wav
    if wav.dim() == 2:
        # [C, T] or [1, T]
        if wav.shape[0] <= 8:
            return wav.mean(dim=0)
        return wav.squeeze(0)
    if wav.dim() == 3:
        return wav.mean(dim=1).squeeze(0)
    raise ValueError(f"Unexpected wav rank {wav.dim()} with shape {tuple(wav.shape)}")


def _to_mono_batch(wav: torch.Tensor) -> torch.Tensor:
    """Normalize waveform input to ``[B, T]`` float32."""
    if wav.dim() == 1:
        return wav.unsqueeze(0)
    if wav.dim() == 2:
        # Ambiguous: [B, T] vs [C, T]. Treat small first dim (<=8) without batch intent as channels.
        return wav
    if wav.dim() == 3:
        return wav.mean(dim=1)
    raise ValueError(f"Unexpected wav rank {wav.dim()} with shape {tuple(wav.shape)}")


def _peak_normalize_waveform(wav: torch.Tensor) -> torch.Tensor:
    """Match the training data loader's per-file peak normalization.

    ``online_degrade_pairs.audio_sources`` resamples first, then divides each
    clean utterance by its absolute peak before cropping/degradation.  The
    inference path must apply the same operation independently at the Dream
    and CFM sample rates; otherwise LongCat's fbank sees a different amplitude
    distribution and its semantic labels can change substantially.
    """
    if not wav.is_floating_point():
        wav = wav.to(torch.float32)
    peak = wav.abs().amax().clamp_min(1e-8)
    return wav / peak


def _pad_mono_waveforms(
    wavs: list[torch.Tensor],
    *,
    max_samples: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad 1-D waveforms to a common length. Returns ``([B, T], lengths)``."""
    if not wavs:
        raise ValueError("wavs must be non-empty")
    lengths = torch.tensor([int(_to_mono_1d(w).numel()) for w in wavs], dtype=torch.long)
    width = int(max_samples if max_samples is not None else lengths.max())
    batch = wavs[0].new_zeros(len(wavs), width)
    for i, wav in enumerate(wavs):
        row = _to_mono_1d(wav).to(dtype=torch.float32)
        batch[i, : row.numel()] = row[:width]
    return batch, lengths


def _scale_sample_lengths(
    lengths: torch.Tensor,
    *,
    source_sample_rate: int,
    target_sample_rate: int,
    max_samples: int,
) -> torch.Tensor:
    if int(source_sample_rate) == int(target_sample_rate):
        scaled = lengths.long()
    else:
        scaled = (lengths.float() * float(target_sample_rate) / float(source_sample_rate)).round().long()
    return torch.clamp(scaled, min=1, max=max_samples)


def _scale_sample_count(num_samples: int, *, source_sample_rate: int, target_sample_rate: int) -> int:
    """Round a sample count across rates. Returns 0 iff ``num_samples <= 0``."""
    if int(num_samples) <= 0:
        return 0
    if int(source_sample_rate) == int(target_sample_rate):
        return int(num_samples)
    return max(1, int(round(float(num_samples) * float(target_sample_rate) / float(source_sample_rate))))


def resolve_audio_backend(
    *,
    audio_backend: AudioBackend | None = None,
    codec: Any | None = None,
) -> AudioBackend:
    """Accept ``AudioBackend`` or legacy ``WavTokenizerCodec`` (``codec=``)."""
    if audio_backend is not None:
        return audio_backend
    if codec is None:
        raise ValueError(
            "Provide audio_backend=... (preferred) or codec=... (WavTokenizer legacy)."
        )
    sample_rate = int(getattr(codec, "sample_rate", 24000))
    return AudioBackend(
        name="wavtokenizer",
        tokenizer=WavTokenizerTargetAdapter(codec),
        decoder=WavTokenizerDecoderAdapter(codec),
        codebook_size=int(getattr(codec, "codebook_size", 4096)),
        token_rate=float(getattr(codec, "token_rate", 75.0)),
        legacy_codec=codec,
    )


def _resample_mono_batch(
    wav: torch.Tensor,
    source_sample_rate: int,
    target_sample_rate: int,
    device: torch.device,
) -> torch.Tensor:
    wav = wav.to(device=device, dtype=torch.float32)
    if int(source_sample_rate) == int(target_sample_rate):
        return wav
    if wav.device.type == "npu":
        from enhance_dream.npu_spectral import get_npu_resampler

        return get_npu_resampler(source_sample_rate, target_sample_rate, wav.device)(wav)
    return torchaudio.functional.resample(wav, source_sample_rate, target_sample_rate)


def _resample_waveform(
    wav: torch.Tensor,
    source_sample_rate: int,
    target_sample_rate: int,
) -> torch.Tensor:
    """Resample channel-major ``[C, T]`` or mono ``[T]`` / ``[1, T]``."""
    if int(source_sample_rate) == int(target_sample_rate):
        return wav
    if wav.dim() == 1:
        return torchaudio.functional.resample(wav, source_sample_rate, target_sample_rate)
    if wav.dim() == 2:
        return torchaudio.functional.resample(wav, source_sample_rate, target_sample_rate)
    raise ValueError(f"Expected wav [T] or [C, T], got {tuple(wav.shape)}")


def _build_dream_prefix_suffix(
    model: DreamAudioEnhancer,
    condition_embeds: torch.Tensor,
    prompt: str,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    batch_size = condition_embeds.shape[0]
    prompts = [prompt] * batch_size
    prompt_embeds = model._prompt_embeds(prompts, batch_size, model.device)[0]
    # task + text_start + prompt + text_end + cond_start
    cond_offset = 2 + int(prompt_embeds.shape[1]) + 2
    prefix = torch.cat(
        [
            model._special_embeds(TASK_RESTORE, batch_size, model.device),
            model._special_embeds(TEXT_START, batch_size, model.device),
            prompt_embeds,
            model._special_embeds(TEXT_END, batch_size, model.device),
            model._special_embeds(COND_START, batch_size, model.device),
            condition_embeds,
            model._special_embeds(COND_END, batch_size, model.device),
            model._special_embeds(TGT_START, batch_size, model.device),
        ],
        dim=1,
    )
    suffix = model._special_embeds(TGT_END, batch_size, model.device)
    return prefix, suffix, int(prefix.shape[1]), cond_offset


def _apply_padding_to_attention(
    attention_mask: torch.Tensor,
    *,
    offset: int,
    target_len: int,
    cond_offset: int,
    cond_len: int,
    code_lengths: torch.Tensor | None,
    condition_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Mask padded condition frames and padded target tokens (training-style)."""
    if condition_mask is not None:
        attention_mask = attention_mask.clone()
        attention_mask[:, cond_offset : cond_offset + cond_len] = condition_mask.to(
            device=attention_mask.device, dtype=torch.bool
        )
    if code_lengths is not None:
        attention_mask = attention_mask.clone() if condition_mask is None else attention_mask
        valid = torch.arange(target_len, device=attention_mask.device).unsqueeze(0) < code_lengths.to(
            device=attention_mask.device
        ).unsqueeze(1)
        attention_mask[:, offset : offset + target_len] = valid
    return attention_mask


def _position_ids_from_attention(attention_mask: torch.Tensor) -> torch.Tensor:
    position_ids = attention_mask.long().cumsum(dim=-1) - 1
    position_ids.masked_fill_(~attention_mask, 1)
    return position_ids


def _pack_generation_inputs(
    model: DreamAudioEnhancer,
    condition_embeds: torch.Tensor,
    target: torch.Tensor,
    prompt: str,
    prefix: torch.Tensor | None = None,
    suffix: torch.Tensor | None = None,
    cond_offset: int | None = None,
    code_lengths: torch.Tensor | None = None,
    condition_mask: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    torch.Tensor | None,
    torch.Tensor | None,
    int,
]:
    if getattr(model, "is_audio_only", False):
        inputs_embeds, attention_mask, position_ids, offset = model.generation_inputs(
            condition_embeds,
            target,
        )
        offset = int(offset)
        # Native layout is bos + cond_start + condition + ... when the model packs
        # a full sequence; stubs may use offset=0 with target-only tensors.
        native_cond_offset = 2 if offset > 0 else 0
        attention_mask = _apply_padding_to_attention(
            attention_mask,
            offset=offset,
            target_len=int(target.shape[1]),
            cond_offset=native_cond_offset,
            cond_len=int(condition_embeds.shape[1]),
            code_lengths=code_lengths,
            condition_mask=condition_mask if offset > 0 else None,
        )
        if code_lengths is not None or (condition_mask is not None and offset > 0):
            position_ids = _position_ids_from_attention(attention_mask)
        return inputs_embeds, attention_mask, position_ids, offset, prefix, suffix, native_cond_offset

    if prefix is None or suffix is None or cond_offset is None:
        prefix, suffix, offset, cond_offset = _build_dream_prefix_suffix(model, condition_embeds, prompt)
    else:
        offset = int(prefix.shape[1])

    batch_size = target.shape[0]
    inputs_embeds = torch.cat([prefix, model._embed_ids(target), suffix], dim=1)
    attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.bool, device=model.device)
    attention_mask = _apply_padding_to_attention(
        attention_mask,
        offset=offset,
        target_len=int(target.shape[1]),
        cond_offset=int(cond_offset),
        cond_len=int(condition_embeds.shape[1]),
        code_lengths=code_lengths,
        condition_mask=condition_mask,
    )
    if code_lengths is None and condition_mask is None:
        position_ids = (
            torch.arange(inputs_embeds.shape[1], device=model.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
    else:
        position_ids = _position_ids_from_attention(attention_mask)
    return inputs_embeds, attention_mask, position_ids, offset, prefix, suffix, int(cond_offset)


def normalize_decode_strategy(strategy: str | None) -> DecodeStrategy:
    name = str(strategy or "legacy").strip().lower()
    if name not in DECODE_STRATEGIES:
        raise ValueError(
            f"Unknown decode_strategy={strategy!r}; expected one of {DECODE_STRATEGIES}"
        )
    return name  # type: ignore[return-value]


def _late_slow_ratio(t: float) -> float:
    """Winner schedule: commit slowly near the end (``1 - (1-t)^2``)."""
    return 1.0 - (1.0 - float(t)) ** 2


def _winner_step_commits(num_tokens: int, steps: int, step_idx: int) -> int:
    """How many new positions to commit at ``step_idx`` under late_slow + round()."""
    t_prev = step_idx / steps
    t_cur = (step_idx + 1) / steps
    return max(
        0,
        round(num_tokens * _late_slow_ratio(t_cur)) - round(num_tokens * _late_slow_ratio(t_prev)),
    )


def _reconsider_visible_count(num_tokens: int, steps: int, step_idx: int) -> int:
    """Cumulative visible-token budget for the reconsider S-curve schedule."""
    if num_tokens <= 0:
        return 0
    progress = min(1.0, max(0.0, (step_idx + 1) / max(int(steps), 1)))
    visible_ratio = math.sin(0.5 * math.pi * progress) ** 2
    return min(num_tokens, max(1, round(num_tokens * visible_ratio)))


def _entropy_confidence(probs_masked: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Higher is better: ``1 - H / log(V)``, matching main's winner search."""
    log_v = math.log(float(max(int(vocab_size), 2)))
    log_probs = torch.log(probs_masked.clamp_min(1e-12))
    entropy = -(probs_masked * log_probs).sum(dim=-1)
    return 1.0 - entropy / log_v


def _select_winner_positions(
    ordered_positions: list[int],
    *,
    num_tokens: int,
    committed_count: int,
    target_commits: int,
    segments: int,
) -> list[int]:
    """
    Winner spatial policy: ``seg25`` then global.

    While fewer than 25% of positions are committed, spread commits across
    ``segments`` temporal bins (default 9). Afterwards, take global top scores.
    """
    if target_commits <= 0 or not ordered_positions:
        return []
    if (committed_count / max(num_tokens, 1)) >= 0.25:
        return ordered_positions[:target_commits]

    seg_count = max(1, int(segments))
    seg_len = max(1, num_tokens // seg_count)
    base = target_commits // seg_count
    rem = target_commits % seg_count
    chosen: list[int] = []
    for seg_idx in range(seg_count):
        lo = seg_idx * seg_len
        hi = num_tokens if seg_idx == seg_count - 1 else (seg_idx + 1) * seg_len
        k = min(base + (1 if seg_idx < rem else 0), len(ordered_positions))
        if k <= 0:
            continue
        chosen.extend([pos for pos in ordered_positions if lo <= pos < hi][:k])
    return chosen


@torch.no_grad()
def restore_codes(
    model: DreamAudioEnhancer,
    condition_embeds: torch.Tensor,
    target_num_tokens: int,
    *,
    steps: int = 32,
    temperature: float = 0.0,
    prompt: str = "Restore the speech and make it sound clean and natural.",
    decode_strategy: str = "legacy",
    winner_segments: int = DEFAULT_WINNER_SEGMENTS,
    code_lengths: torch.Tensor | None = None,
    condition_mask: torch.Tensor | None = None,
) -> torch.LongTensor:
    """
    Iterative masked-token restoration for a batch of targets.

    ``condition_embeds`` is ``[B, Ls, H]``. Sequence layout matches training
    ``pack_training_batch`` for Dream; native audio DLM uses ``generation_inputs``.

    When ``code_lengths`` / ``condition_mask`` are set, padded target tokens and
    padded condition frames are excluded from attention (same as varlen train).

    ``decode_strategy``:
      - ``legacy``: linear schedule + max-prob confidence (current default).
      - ``winner``: main-branch winner — late_slow schedule + entropy score +
        seg25 spatial spreading (no correction). Always greedy (argmax);
        ``temperature`` is ignored.
      - ``reconsider``: S-curve visible budget + entropy score + global reversible
        remasking. Previously visible low-confidence tokens may be displaced by
        stronger new candidates. Always greedy; ``temperature`` is ignored.
    """
    strategy = normalize_decode_strategy(decode_strategy)
    if winner_segments <= 0:
        raise ValueError(f"winner_segments must be positive, got {winner_segments}")

    model.eval()
    # Oracle evaluation supplies clean tokens for the same window. Everything
    # downstream (CFM condition, lengths, vocoder and stitching) stays shared.
    oracle = getattr(model, "oracle_codes", None)
    if callable(oracle):
        return oracle(target_num_tokens, code_lengths)
    if condition_embeds.dim() != 3:
        raise ValueError(f"Expected condition_embeds [B, Ls, H], got {tuple(condition_embeds.shape)}")

    batch_size = int(condition_embeds.shape[0])
    L = int(target_num_tokens)
    steps = max(1, int(steps))
    if code_lengths is not None:
        code_lengths = code_lengths.to(device=model.device, dtype=torch.long).view(batch_size)
        code_lengths = torch.clamp(code_lengths, min=1, max=L)
    target = torch.full(
        (batch_size, L),
        model.mask_token_id,
        dtype=torch.long,
        device=model.device,
    )
    if code_lengths is not None:
        pad = torch.arange(L, device=model.device).unsqueeze(0) >= code_lengths.unsqueeze(1)
        dummy = torch.zeros((1, 1), dtype=torch.long, device=model.device)
        pad_lm_id = int(model.audio_codes_to_lm_ids(dummy).reshape(-1)[0])
        target = target.masked_fill(pad, pad_lm_id)
    prefix = None
    suffix = None
    cond_offset = None
    committed_counts = [0] * batch_size
    candidate_tokens = target.clone() if strategy == "reconsider" else None
    confidence_cache = (
        torch.full((batch_size, L), -torch.inf, dtype=torch.float32, device=model.device)
        if strategy == "reconsider"
        else None
    )
    pack_kwargs = {
        "code_lengths": code_lengths,
        "condition_mask": condition_mask,
    }

    for step_idx in range(steps):
        inputs_embeds, attention_mask, position_ids, offset, prefix, suffix, cond_offset = _pack_generation_inputs(
            model,
            condition_embeds,
            target,
            prompt,
            prefix=prefix,
            suffix=suffix,
            cond_offset=cond_offset,
            **pack_kwargs,
        )
        audio_logits, _ = model.forward_audio_logits(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        audio_logits = _align_logits(model, audio_logits)[:, offset : offset + L, :]
        vocab_size = int(audio_logits.shape[-1])

        if strategy in {"winner", "reconsider"} or temperature is None or temperature <= 0:
            probs = torch.softmax(audio_logits.float(), dim=-1)
            pred_codes = probs.argmax(dim=-1)
        else:
            probs = torch.softmax(audio_logits.float() / temperature, dim=-1)
            pred_codes = torch.multinomial(
                probs.reshape(-1, probs.shape[-1]),
                num_samples=1,
            ).view(batch_size, L)

        pred_lm_ids = model.audio_codes_to_lm_ids(pred_codes)

        any_masked = False
        for batch_index in range(batch_size):
            row_L = L if code_lengths is None else int(code_lengths[batch_index])
            masked_indices = target[batch_index, :row_L].eq(model.mask_token_id).nonzero(as_tuple=False).view(-1)
            if masked_indices.numel() == 0:
                continue
            any_masked = True

            if strategy == "winner":
                num_to_fill = _winner_step_commits(row_L, steps, step_idx)
                if num_to_fill <= 0:
                    continue
                scores = _entropy_confidence(probs[batch_index, masked_indices], vocab_size)
                order = masked_indices[torch.argsort(scores, descending=True)].tolist()
                chosen_list = _select_winner_positions(
                    order,
                    num_tokens=row_L,
                    committed_count=committed_counts[batch_index],
                    target_commits=num_to_fill,
                    segments=winner_segments,
                )
                if not chosen_list:
                    continue
                chosen = torch.tensor(chosen_list, dtype=torch.long, device=target.device)
                target[batch_index, chosen] = pred_lm_ids[batch_index, chosen]
                committed_counts[batch_index] += int(chosen.numel())
            elif strategy == "reconsider":
                if candidate_tokens is None or confidence_cache is None:
                    raise RuntimeError("reconsider state was not initialized")
                scores = _entropy_confidence(probs[batch_index, masked_indices], vocab_size)
                candidate_tokens[batch_index, masked_indices] = pred_lm_ids[
                    batch_index, masked_indices
                ]
                confidence_cache[batch_index, masked_indices] = scores

                visible_count = _reconsider_visible_count(row_L, steps, step_idx)
                chosen = torch.topk(
                    confidence_cache[batch_index, :row_L],
                    k=visible_count,
                ).indices
                # The visible budget grows monotonically, but membership is
                # reversible: a stale low-confidence token can be masked again
                # when a stronger newly predicted candidate displaces it.
                target[batch_index, :row_L] = model.mask_token_id
                target[batch_index, chosen] = candidate_tokens[batch_index, chosen]
            else:
                previous_total = int(row_L * step_idx / steps)
                next_total = int(row_L * (step_idx + 1) / steps)
                num_to_fill = max(1, next_total - previous_total)
                confidence = probs[batch_index].max(dim=-1).values
                chosen = masked_indices[
                    torch.topk(
                        confidence[masked_indices],
                        k=min(num_to_fill, masked_indices.numel()),
                    ).indices
                ]
                target[batch_index, chosen] = pred_lm_ids[batch_index, chosen]
        if not any_masked:
            break

    leftover = target.eq(model.mask_token_id)
    if leftover.any():
        inputs_embeds, attention_mask, position_ids, offset, prefix, suffix, cond_offset = _pack_generation_inputs(
            model,
            condition_embeds,
            target,
            prompt,
            prefix=prefix,
            suffix=suffix,
            cond_offset=cond_offset,
            **pack_kwargs,
        )
        audio_logits, _ = model.forward_audio_logits(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        audio_logits = _align_logits(model, audio_logits)[:, offset : offset + L, :]
        pred_lm_ids = model.audio_codes_to_lm_ids(audio_logits.argmax(dim=-1))
        target[leftover] = pred_lm_ids[leftover]

    # Keep the final two-step (or multi-step) Dream token IDs available to
    # inference callers.  They are detached immediately so retaining an
    # utterance's tokens does not retain the model graph or NPU storage.
    codes = model.lm_ids_to_audio_codes(target)
    model._last_pred_codes = codes.detach().cpu()
    return codes


@torch.no_grad()
def restore_waveform_chunks(
    wav_batch: torch.Tensor,
    *,
    model: DreamAudioEnhancer,
    source_sample_rate: int,
    audio_backend: AudioBackend | None = None,
    codec: Any | None = None,
    steps: int = 32,
    temperature: float = 0.0,
    prompt: str = "Restore the speech and make it sound clean and natural.",
    decode_strategy: str = "legacy",
    winner_segments: int = DEFAULT_WINNER_SEGMENTS,
    cfm_condition_wav: torch.Tensor | None = None,
    cfm_condition_sample_rate: int | None = None,
    valid_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """
    Restore a batch of mono waveforms.

    Args:
        wav_batch: ``[B, T]`` (or ``[T]``) at ``source_sample_rate``.
        audio_backend: preferred encode/decode backend.
        codec: legacy ``WavTokenizerCodec`` alias (wrapped automatically).
        cfm_condition_wav: optional CFM condition. Dream still conditions on
            ``wav_batch``. Prefer a native decoder-rate waveform (e.g. 24 kHz
            for SenSE CFM). When omitted, CFM condition is resampled from
            ``wav_batch`` to the decoder rate (lossy if Dream already runs below
            that rate).
        cfm_condition_sample_rate: sample rate of ``cfm_condition_wav``.
            Defaults to ``source_sample_rate`` when the override is set.
        valid_lengths: optional ``[B]`` unpadded sample counts at
            ``source_sample_rate``. When set, right-padded frames are ignored
            via a padding mask (varlen train / batched inference). When
            omitted, the full ``T`` is treated as valid (fixed-length pad-to-window).

    Returns:
        ``(restored_batch, num_tokens)`` where ``restored_batch`` is ``[B, T_out]``
        on CPU at the decoder sample rate.
    """
    backend = resolve_audio_backend(audio_backend=audio_backend, codec=codec)
    tokenizer = backend.tokenizer
    decoder = backend.decoder
    backend_sr = int(tokenizer.sample_rate)
    output_sr = int(decoder.sample_rate)

    model.eval()
    wav_batch = _to_mono_batch(wav_batch).to(device=model.device, dtype=torch.float32)
    if wav_batch.dim() != 2:
        raise ValueError(f"Expected wav_batch [B, T], got {tuple(wav_batch.shape)}")

    wav_for_tokens = _resample_mono_batch(
        wav_batch, source_sample_rate, backend_sr, device=torch.device(tokenizer.device)
    )

    token_valid = None
    if valid_lengths is not None:
        token_valid = valid_lengths.to(device=wav_batch.device, dtype=torch.long).view(wav_batch.shape[0])
        token_valid = torch.clamp(token_valid, min=1, max=wav_batch.shape[-1])

    condition_mask = None
    code_lengths = None
    if token_valid is None:
        L = int(tokenizer.encode_wav(wav_for_tokens[:1]).shape[1])
        condition_embeds = model.encode_condition(
            wav_batch,
            sample_rate=source_sample_rate,
            target_len=L,
        )
    else:
        backend_valid = _scale_sample_lengths(
            token_valid,
            source_sample_rate=source_sample_rate,
            target_sample_rate=backend_sr,
            max_samples=wav_for_tokens.shape[-1],
        )
        encode_with_lengths = getattr(tokenizer, "encode_wav_with_lengths", None)
        if callable(encode_with_lengths):
            _, code_lengths = encode_with_lengths(
                wav_for_tokens,
                sample_rate=backend_sr,
                valid_lengths=backend_valid.to(device=wav_for_tokens.device),
            )
            L = int(code_lengths.max())
        else:
            row_lens: list[int] = []
            for i in range(wav_for_tokens.shape[0]):
                n = int(backend_valid[i])
                row_lens.append(int(tokenizer.encode_wav(wav_for_tokens[i : i + 1, :n]).shape[1]))
            L = max(row_lens)
            code_lengths = torch.tensor(row_lens, dtype=torch.long)
        code_lengths = code_lengths.to(device=model.device, dtype=torch.long)
        encode_masked = getattr(model, "_encode_condition_with_mask", None)
        if callable(encode_masked):
            condition_embeds, condition_mask = encode_masked(
                wav_batch,
                sample_rate=source_sample_rate,
                target_len=L,
                valid_lengths=token_valid,
                code_lengths=code_lengths,
            )
        else:
            try:
                condition_embeds = model.encode_condition(
                    wav_batch,
                    sample_rate=source_sample_rate,
                    target_len=L,
                    valid_lengths=token_valid,
                    code_lengths=code_lengths,
                )
            except TypeError:
                condition_embeds = model.encode_condition(
                    wav_batch,
                    sample_rate=source_sample_rate,
                    target_len=L,
                )
            condition_mask = torch.arange(L, device=model.device).unsqueeze(0) < code_lengths.unsqueeze(1)

    pred_codes = restore_codes(
        model,
        condition_embeds,
        L,
        steps=steps,
        temperature=temperature,
        prompt=prompt,
        decode_strategy=decode_strategy,
        winner_segments=winner_segments,
        code_lengths=code_lengths,
        condition_mask=condition_mask,
    )
    if code_lengths is not None:
        pad_codes = torch.arange(L, device=pred_codes.device).unsqueeze(0) >= code_lengths.to(
            device=pred_codes.device
        ).unsqueeze(1)
        pred_codes = pred_codes.masked_fill(pad_codes, 0)

    if getattr(model, "_capture_token_chunks", None) is not None:
        lengths = code_lengths.tolist() if code_lengths is not None else [L] * len(pred_codes)
        for row, length in zip(pred_codes.detach().cpu(), lengths):
            model._capture_token_chunks.append(row[:int(length)].tolist())

    # CFM / BigVGAN condition at the decoder rate (e.g. 24 kHz). Prefer a
    # caller-supplied native-rate waveform over upsampling the Dream path.
    if cfm_condition_wav is not None:
        cond_sr = int(
            cfm_condition_sample_rate if cfm_condition_sample_rate is not None else source_sample_rate
        )
        cond_batch = _to_mono_batch(cfm_condition_wav).to(device=wav_for_tokens.device, dtype=torch.float32)
        if cond_batch.shape[0] != wav_batch.shape[0]:
            raise ValueError(
                f"cfm_condition_wav batch {cond_batch.shape[0]} != wav_batch {wav_batch.shape[0]}"
            )
        decode_cond = _resample_mono_batch(
            cond_batch, cond_sr, output_sr, device=torch.device(tokenizer.device)
        )
    else:
        decode_cond = _resample_mono_batch(
            wav_batch, source_sample_rate, output_sr, device=torch.device(tokenizer.device)
        )
    target_cfm_len = _scale_sample_count(
        int(wav_batch.shape[-1]),
        source_sample_rate=source_sample_rate,
        target_sample_rate=output_sr,
    )
    if decode_cond.shape[-1] != target_cfm_len:
        fitted = [_fit_restored_length(decode_cond[i], target_cfm_len) for i in range(decode_cond.shape[0])]
        decode_cond = torch.stack(fitted, dim=0)

    cfm_valid = None
    if token_valid is not None:
        cfm_valid = _scale_sample_lengths(
            token_valid,
            source_sample_rate=source_sample_rate,
            target_sample_rate=output_sr,
            max_samples=decode_cond.shape[-1],
        )

    enhanced = decoder.decode_to_wav(
        pred_codes,
        condition_wav=decode_cond,
        condition_sample_rate=output_sr,
        valid_lengths=cfm_valid,
        code_lengths=code_lengths,
    )
    if enhanced.dim() == 1:
        enhanced = enhanced.unsqueeze(0)
    elif enhanced.dim() == 3:
        enhanced = enhanced.mean(dim=1)
    # Align by duration. S3/model input may be 16 kHz while the frozen SenSE
    # CFM/BigVGAN decoder emits 24 kHz.
    target_len = int(round(wav_for_tokens.shape[-1] * float(output_sr) / float(backend_sr)))
    if enhanced.shape[-1] != target_len:
        fitted = [_fit_restored_length(enhanced[i], target_len) for i in range(enhanced.shape[0])]
        enhanced = torch.stack(fitted, dim=0)
    return enhanced.detach().cpu().float(), L


@torch.no_grad()
def restore_waveform_chunk(
    wav_source: torch.Tensor,
    *,
    model: DreamAudioEnhancer,
    source_sample_rate: int,
    audio_backend: AudioBackend | None = None,
    codec: Any | None = None,
    steps: int = 32,
    temperature: float = 0.0,
    prompt: str = "Restore the speech and make it sound clean and natural.",
    decode_strategy: str = "legacy",
    winner_segments: int = DEFAULT_WINNER_SEGMENTS,
    cfm_condition_wav: torch.Tensor | None = None,
    cfm_condition_sample_rate: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Restore one fixed-length waveform chunk. Thin wrapper over the batched path."""
    restored_batch, num_tokens = restore_waveform_chunks(
        _to_mono_1d(wav_source).unsqueeze(0),
        audio_backend=audio_backend,
        codec=codec,
        model=model,
        source_sample_rate=source_sample_rate,
        steps=steps,
        temperature=temperature,
        prompt=prompt,
        decode_strategy=decode_strategy,
        winner_segments=winner_segments,
        cfm_condition_wav=(
            None if cfm_condition_wav is None else _to_mono_1d(cfm_condition_wav).unsqueeze(0)
        ),
        cfm_condition_sample_rate=cfm_condition_sample_rate,
    )
    return restored_batch[0], num_tokens


def _chunk_starts(num_samples: int, chunk_samples: int, hop_samples: int) -> list[int]:
    """Sliding-window starts; final window is end-aligned when the utterance is long enough.

    Used by the **fixed-length** restore path, where every Dream window must have
    exactly ``chunk_samples`` of audio (pad the tail if needed).
    """
    if num_samples <= 0:
        return [0]
    if num_samples <= chunk_samples:
        return [0]
    if hop_samples <= 0:
        raise ValueError(f"hop_samples must be positive, got {hop_samples}")

    starts = list(range(0, num_samples - chunk_samples + 1, hop_samples))
    last = num_samples - chunk_samples
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _varlen_chunk_starts(num_samples: int, chunk_samples: int, hop_samples: int) -> list[int]:
    """Sliding-window starts for variable-length restore; last window may be short.

    Hop is held fixed. The final start is *not* end-aligned to ``num_samples -
    chunk_samples``, so a 10.1 s clip with a 10 s cap / 1 s overlap becomes
    ``[0.0, 9.0]`` rather than ``[0.0, 0.1]``.
    """
    if num_samples <= 0:
        return [0]
    if chunk_samples <= 0:
        raise ValueError(f"chunk_samples must be positive, got {chunk_samples}")
    if hop_samples <= 0:
        raise ValueError(f"hop_samples must be positive, got {hop_samples}")

    starts = [0]
    while starts[-1] + chunk_samples < num_samples:
        starts.append(starts[-1] + hop_samples)
    return starts


def _fit_restored_length(restored: torch.Tensor, target_len: int) -> torch.Tensor:
    """Crop or pad restored audio so it covers exactly ``target_len`` samples."""
    if restored.numel() == target_len:
        return restored
    if restored.numel() > target_len:
        return restored[:target_len]
    return F.pad(restored, (0, target_len - restored.numel()))


def _stitch_chunks_with_crossfade(
    restored_chunks: list[torch.Tensor],
    starts: list[int],
    total_samples: int,
) -> torch.Tensor:
    """
    Sequential linear crossfade stitch.

    Each ``restored_chunks[i]`` is already trimmed/padded to the valid source span
    starting at ``starts[i]``. Overlap length between neighbors is inferred from
    the start positions (``len(prev) - (next_start - prev_start)``).
    """
    if not restored_chunks:
        return torch.zeros(0, dtype=torch.float32)

    out = restored_chunks[0].clone()
    for start, chunk in zip(starts[1:], restored_chunks[1:]):
        overlap = int(out.numel()) - int(start)
        if overlap > 0:
            overlap = min(overlap, int(chunk.numel()), int(out.numel()))
            if overlap > 0:
                fade_out = torch.linspace(1.0, 0.0, overlap, dtype=out.dtype)
                fade_in = 1.0 - fade_out
                out[-overlap:] = out[-overlap:] * fade_out + chunk[:overlap] * fade_in
                out = torch.cat([out, chunk[overlap:]], dim=0)
            else:
                out = torch.cat([out, chunk], dim=0)
        elif overlap == 0:
            out = torch.cat([out, chunk], dim=0)
        else:
            # Rare gap if start positions jump past the current output.
            gap = -overlap
            out = torch.cat([out, torch.zeros(gap, dtype=out.dtype), chunk], dim=0)

    if out.numel() >= total_samples:
        return out[:total_samples]
    return F.pad(out, (0, total_samples - out.numel()))


def _restore_chunk_batch_with_oom_fallback(
    wav_batch: torch.Tensor,
    *,
    model: DreamAudioEnhancer,
    source_sample_rate: int,
    audio_backend: AudioBackend | None,
    codec: Any | None,
    steps: int,
    temperature: float,
    prompt: str,
    decode_strategy: str,
    winner_segments: int,
    cfm_condition_wav: torch.Tensor | None = None,
    cfm_condition_sample_rate: int | None = None,
    valid_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Try full batch restore; on CUDA OOM, split in half until singles succeed."""
    try:
        return restore_waveform_chunks(
            wav_batch,
            audio_backend=audio_backend,
            codec=codec,
            model=model,
            source_sample_rate=source_sample_rate,
            steps=steps,
            temperature=temperature,
            prompt=prompt,
            decode_strategy=decode_strategy,
            winner_segments=winner_segments,
            cfm_condition_wav=cfm_condition_wav,
            cfm_condition_sample_rate=cfm_condition_sample_rate,
            valid_lengths=valid_lengths,
        )
    except Exception as exc:
        if not is_oom_error(exc):
            raise
        if wav_batch.shape[0] <= 1:
            raise
        empty_cache()
        mid = wav_batch.shape[0] // 2
        cond_left = None if cfm_condition_wav is None else cfm_condition_wav[:mid]
        cond_right = None if cfm_condition_wav is None else cfm_condition_wav[mid:]
        len_left = None if valid_lengths is None else valid_lengths[:mid]
        len_right = None if valid_lengths is None else valid_lengths[mid:]
        left, left_tokens = _restore_chunk_batch_with_oom_fallback(
            wav_batch[:mid],
            audio_backend=audio_backend,
            codec=codec,
            model=model,
            source_sample_rate=source_sample_rate,
            steps=steps,
            temperature=temperature,
            prompt=prompt,
            decode_strategy=decode_strategy,
            winner_segments=winner_segments,
            cfm_condition_wav=cond_left,
            cfm_condition_sample_rate=cfm_condition_sample_rate,
            valid_lengths=len_left,
        )
        right, right_tokens = _restore_chunk_batch_with_oom_fallback(
            wav_batch[mid:],
            audio_backend=audio_backend,
            codec=codec,
            model=model,
            source_sample_rate=source_sample_rate,
            steps=steps,
            temperature=temperature,
            prompt=prompt,
            decode_strategy=decode_strategy,
            winner_segments=winner_segments,
            cfm_condition_wav=cond_right,
            cfm_condition_sample_rate=cfm_condition_sample_rate,
            valid_lengths=len_right,
        )
        return torch.cat([left, right], dim=0), max(left_tokens, right_tokens)


@torch.no_grad()
def restore_waveform_chunked(
    wav_source: torch.Tensor,
    *,
    model: DreamAudioEnhancer,
    source_sample_rate: int,
    audio_backend: AudioBackend | None = None,
    codec: Any | None = None,
    chunk_seconds: float = 3.0,
    overlap_seconds: float = 1.0,
    chunk_batch_size: int = 4,
    steps: int = 32,
    temperature: float = 0.0,
    prompt: str = "Restore the speech and make it sound clean and natural.",
    decode_strategy: str = "legacy",
    winner_segments: int = DEFAULT_WINNER_SEGMENTS,
    cfm_condition_wav: torch.Tensor | None = None,
    cfm_condition_sample_rate: int | None = None,
    variable_length: bool = False,
) -> tuple[torch.Tensor, dict]:
    """
    Restore a long waveform with overlapping windows.

    Default: 3.0 s windows with 1.0 s overlap (hop = 2.0 s).

    ``variable_length=False`` (fixed-length training): every restore window is
    padded/end-aligned to ``chunk_seconds`` with no mask. Short files are
    padded to the window. The last window is forced to the file end so it is
    also exactly ``chunk_seconds`` long.

    ``variable_length=True``: hop stays fixed and the last window may be
    shorter than ``chunk_seconds``. That short tail is still padded to the
    window width so tensors can stack, but ``valid_lengths`` is passed so
    tokenizer / Dream / CFM see the real duration. Adjacent windows keep the
    configured overlap (no near-full-window crossfade just past the cap).
    """
    strategy = normalize_decode_strategy(decode_strategy)
    backend = resolve_audio_backend(audio_backend=audio_backend, codec=codec)
    output_sr = int(backend.decoder.sample_rate)

    if chunk_seconds <= 0:
        raise ValueError(f"chunk_seconds must be positive, got {chunk_seconds}")
    if overlap_seconds < 0:
        raise ValueError(f"overlap_seconds must be >= 0, got {overlap_seconds}")
    if overlap_seconds >= chunk_seconds:
        raise ValueError(
            f"overlap_seconds ({overlap_seconds}) must be smaller than chunk_seconds ({chunk_seconds})"
        )
    if chunk_batch_size <= 0:
        raise ValueError(f"chunk_batch_size must be positive, got {chunk_batch_size}")

    wav_source = _to_mono_1d(wav_source).to(dtype=torch.float32)
    chunk_samples = int(round(source_sample_rate * float(chunk_seconds)))
    overlap_samples = int(round(source_sample_rate * float(overlap_seconds)))
    hop_samples = chunk_samples - overlap_samples
    if chunk_samples <= 0 or hop_samples <= 0:
        raise ValueError(
            f"Invalid chunk/hop samples: chunk={chunk_samples}, hop={hop_samples}, "
            f"sr={source_sample_rate}"
        )
    # Chunking is planned in source_sample_rate (e.g. Dream 16 kHz). Each chunk is
    # restored via restore_waveform, which resamples to tokenizer rate (e.g. 24 kHz
    # WavTokenizer) and returns decoder-rate audio; stitch below scales starts /
    # lengths to output_sr. source_sample_rate may differ from the tokenizer rate.

    total = int(wav_source.numel())
    starts = (
        _varlen_chunk_starts(total, chunk_samples, hop_samples)
        if variable_length
        else _chunk_starts(total, chunk_samples, hop_samples)
    )

    padded_chunks: list[torch.Tensor] = []
    valid_lengths: list[int] = []
    for start in starts:
        end = min(start + chunk_samples, total)
        valid = end - start
        chunk = wav_source[start:end]
        if valid < chunk_samples:
            chunk = F.pad(chunk, (0, chunk_samples - valid))
        padded_chunks.append(chunk)
        valid_lengths.append(valid)

    wav_all = torch.stack(padded_chunks, dim=0)
    cond_all: torch.Tensor | None = None
    cfm_sr = int(
        cfm_condition_sample_rate
        if cfm_condition_sample_rate is not None
        else (output_sr if cfm_condition_wav is not None else source_sample_rate)
    )
    if cfm_condition_wav is not None:
        cfm_total = _scale_sample_count(
            total, source_sample_rate=source_sample_rate, target_sample_rate=cfm_sr
        )
        cfm_chunk_samples = _scale_sample_count(
            chunk_samples, source_sample_rate=source_sample_rate, target_sample_rate=cfm_sr
        )
        cond_src = _fit_restored_length(
            _to_mono_1d(cfm_condition_wav).to(dtype=torch.float32), cfm_total
        )
        padded_cond: list[torch.Tensor] = []
        for start, valid in zip(starts, valid_lengths):
            c_start = _scale_sample_count(
                start, source_sample_rate=source_sample_rate, target_sample_rate=cfm_sr
            )
            c_valid = _scale_sample_count(
                valid, source_sample_rate=source_sample_rate, target_sample_rate=cfm_sr
            )
            c_start = min(c_start, max(0, int(cond_src.numel()) - 1))
            chunk = cond_src[c_start : c_start + c_valid]
            if int(chunk.numel()) < cfm_chunk_samples:
                chunk = F.pad(chunk, (0, cfm_chunk_samples - int(chunk.numel())))
            elif int(chunk.numel()) > cfm_chunk_samples:
                chunk = chunk[:cfm_chunk_samples]
            padded_cond.append(chunk)
        cond_all = torch.stack(padded_cond, dim=0)
    restored_all = torch.empty(0)
    token_counts: list[int] = []
    effective_batch = max(1, int(chunk_batch_size))

    for batch_start in range(0, wav_all.shape[0], effective_batch):
        batch = wav_all[batch_start : batch_start + effective_batch]
        cond_batch = None if cond_all is None else cond_all[batch_start : batch_start + effective_batch]
        batch_valid = None
        if variable_length:
            batch_valid = torch.tensor(
                valid_lengths[batch_start : batch_start + batch.shape[0]],
                dtype=torch.long,
            )
        restored_batch, num_tokens = _restore_chunk_batch_with_oom_fallback(
            batch,
            audio_backend=backend,
            codec=None,
            model=model,
            source_sample_rate=source_sample_rate,
            steps=steps,
            temperature=temperature,
            prompt=prompt,
            decode_strategy=strategy,
            winner_segments=winner_segments,
            cfm_condition_wav=cond_batch,
            cfm_condition_sample_rate=None if cond_batch is None else cfm_sr,
            valid_lengths=batch_valid,
        )
        if restored_all.numel() == 0:
            restored_all = restored_batch
        else:
            restored_all = torch.cat([restored_all, restored_batch], dim=0)
        token_counts.extend([num_tokens] * batch.shape[0])

    output_valid_lengths = [
        max(1, int(round(length * float(output_sr) / float(source_sample_rate))))
        for length in valid_lengths
    ]
    output_starts = [
        int(round(start * float(output_sr) / float(source_sample_rate)))
        for start in starts
    ]
    output_total = int(round(total * float(output_sr) / float(source_sample_rate)))
    restored_parts = [
        _fit_restored_length(restored_all[i], output_valid_lengths[i])
        for i in range(restored_all.shape[0])
    ]
    wav_out = _stitch_chunks_with_crossfade(restored_parts, output_starts, output_total)
    info = {
        "chunk_seconds": float(chunk_seconds),
        "overlap_seconds": float(overlap_seconds),
        "hop_seconds": float(hop_samples) / float(source_sample_rate),
        "chunk_batch_size": int(effective_batch),
        "chunk_samples": int(chunk_samples),
        "overlap_samples": int(overlap_samples),
        "hop_samples": int(hop_samples),
        "num_chunks": len(starts),
        "input_samples": total,
        "output_sample_rate": output_sr,
        "num_tokens": int(sum(token_counts)),
        "audio_backend": backend.name,
        "token_rate": float(backend.token_rate),
        "decode_strategy": strategy,
        "winner_segments": int(winner_segments) if strategy == "winner" else None,
        "cfm_condition_override": bool(cfm_condition_wav is not None),
        "restore_mode": "variable_length_chunked" if variable_length else "fixed_length",
        "pred_token_ids": getattr(model, "_last_pred_codes", None).tolist()
        if getattr(model, "_last_pred_codes", None) is not None else None,
    }
    return wav_out, info


@torch.no_grad()
def restore_waveforms_varlen(
    wavs: list[torch.Tensor],
    *,
    model: DreamAudioEnhancer,
    source_sample_rate: int,
    audio_backend: AudioBackend | None = None,
    codec: Any | None = None,
    cfm_wavs: list[torch.Tensor] | None = None,
    steps: int = 32,
    temperature: float = 0.0,
    prompt: str = "Restore the speech and make it sound clean and natural.",
    decode_strategy: str = "legacy",
    winner_segments: int = DEFAULT_WINNER_SEGMENTS,
) -> tuple[list[torch.Tensor], dict]:
    """
    Restore one or more utterances at native length (variable-length training).

    Waveforms are right-padded to the batch max only so they can share a
    forward; ``valid_lengths`` / attention masks ignore that pad.
    """
    if not wavs:
        raise ValueError("restore_waveforms_varlen requires at least one waveform")
    strategy = normalize_decode_strategy(decode_strategy)
    backend = resolve_audio_backend(audio_backend=audio_backend, codec=codec)
    output_sr = int(backend.decoder.sample_rate)
    wav_batch, lengths = _pad_mono_waveforms([_to_mono_1d(w).to(dtype=torch.float32) for w in wavs])
    cfm_batch = None
    cfm_sr = output_sr
    if cfm_wavs is not None:
        if len(cfm_wavs) != len(wavs):
            raise ValueError(f"cfm_wavs has {len(cfm_wavs)} items, expected {len(wavs)}")
        # Prefer decoder-rate CFM conditions (time-aligned to Dream lengths).
        aligned = []
        for i in range(len(wavs)):
            target = _scale_sample_count(
                int(lengths[i]),
                source_sample_rate=source_sample_rate,
                target_sample_rate=cfm_sr,
            )
            aligned.append(
                _fit_restored_length(_to_mono_1d(cfm_wavs[i]).to(dtype=torch.float32), target)
            )
        cfm_batch, _ = _pad_mono_waveforms(aligned)

    restored, num_tokens = _restore_chunk_batch_with_oom_fallback(
        wav_batch,
        audio_backend=backend,
        codec=None,
        model=model,
        source_sample_rate=source_sample_rate,
        steps=steps,
        temperature=temperature,
        prompt=prompt,
        decode_strategy=strategy,
        winner_segments=winner_segments,
        cfm_condition_wav=cfm_batch,
        cfm_condition_sample_rate=None if cfm_batch is None else cfm_sr,
        valid_lengths=lengths,
    )
    backend_sr = int(backend.decoder.sample_rate)
    out_lengths = _scale_sample_lengths(
        lengths,
        source_sample_rate=source_sample_rate,
        target_sample_rate=backend_sr,
        max_samples=restored.shape[-1],
    )
    parts = [_fit_restored_length(restored[i], int(out_lengths[i])) for i in range(len(wavs))]
    info = {
        "restore_mode": "variable_length",
        "chunk_seconds": None,
        "overlap_seconds": 0.0,
        "hop_seconds": None,
        "chunk_batch_size": len(wavs),
        "num_chunks": 1,
        "num_tokens": int(num_tokens),
        "input_samples": int(lengths.sum()),
        "audio_backend": backend.name,
        "token_rate": float(backend.token_rate),
        "decode_strategy": strategy,
        "winner_segments": int(winner_segments) if strategy == "winner" else None,
        "cfm_condition_override": bool(cfm_wavs is not None),
        "file_batch_size": len(wavs),
        "pred_token_ids": getattr(model, "_last_pred_codes", None).tolist()
        if getattr(model, "_last_pred_codes", None) is not None else None,
    }
    return parts, info


def uses_native_varlen_restore(
    num_samples: int,
    *,
    sample_rate: int,
    max_seconds: float,
    variable_length: bool,
) -> bool:
    """Whether a clip should be restored at native length (varlen, within train cap)."""
    if not variable_length:
        return False
    cap = max(1, int(round(float(max_seconds) * int(sample_rate))))
    return int(num_samples) <= cap


@torch.no_grad()
def enhance_one_file(
    degraded_path: str,
    output_path: str,
    codec: Any | None = None,
    model: DreamAudioEnhancer | None = None,
    *,
    audio_backend: AudioBackend | None = None,
    steps: int = 32,
    temperature: float = 0.0,
    source_sample_rate: int = 24000,
    chunk_seconds: float = 3.0,
    overlap_seconds: float = 1.0,
    chunk_batch_size: int = 4,
    prompt: str = "Restore the speech and make it sound clean and natural.",
    decode_strategy: str = "legacy",
    winner_segments: int = DEFAULT_WINNER_SEGMENTS,
    cfm_condition_path: str | None = None,
    variable_length: bool = False,
    noisy_normalization: str = "peak",
    output_peak_guard: bool = False,
) -> dict:
    """
    Restore one degraded audio file.

    ``variable_length=False`` (fixed-length training): overlapping
    ``chunk_seconds`` windows; clips shorter than the window are padded to it.

    ``variable_length=True``: native length when the clip is at most
    ``chunk_seconds`` (train max). Longer files use overlapping
    ``chunk_seconds`` windows so restore never exceeds the training cap; the
    last window may be shorter than the cap and keeps the configured overlap.

    Prefer ``audio_backend=...``; ``codec=`` remains for WavTokenizer legacy callers.
    Use ``decode_strategy="winner"`` for late_slow + entropy + seg25, or
    ``decode_strategy="reconsider"`` for S-curve reversible global remasking.
    SenSE CFM always receives a condition at the decoder sample rate (typically
    24 kHz), resampled from the original file rate so a 16 kHz Dream path does
    not force a lossy 24k→16k→24k round-trip. ``cfm_condition_path`` optionally
    swaps in an oracle-clean (or other) CFM condition at that same decoder rate;
    Dream still conditions on the degraded file at ``source_sample_rate``.

    ``noisy_normalization="none"`` preserves the observed waveform gain.
    Training normalizes clean speech before degradation, which does not imply
    independently peak-normalizing the resulting noisy condition. ``peak`` is
    retained for reproducing historical runs using that preprocessing.
    ``output_peak_guard`` applies one attenuation factor to the final utterance
    only when necessary to avoid clipping during PCM16 export.
    """
    if model is None:
        raise ValueError("enhance_one_file requires model=...")
    if noisy_normalization not in {"none", "peak"}:
        raise ValueError(f"Unknown noisy_normalization={noisy_normalization!r}")
    normalize = _peak_normalize_waveform if noisy_normalization == "peak" else lambda wav: wav
    strategy = normalize_decode_strategy(decode_strategy)
    backend = resolve_audio_backend(audio_backend=audio_backend, codec=codec)
    model.eval()

    model._capture_token_chunks = []

    wav_native, in_sr = load_audio(degraded_path)
    wav_native = convert_channels(wav_native, 1)
    wav_native = _to_mono_1d(wav_native).cpu()
    # Apply the explicitly selected input policy before planning windows.
    wav_source = normalize(
        _resample_waveform(wav_native, in_sr, source_sample_rate)
    )
    wav_source = _to_mono_1d(wav_source).cpu()

    decoder_sr = int(backend.decoder.sample_rate)
    if cfm_condition_path:
        cond_src, cond_sr = load_audio(cfm_condition_path)
        cond_src = convert_channels(cond_src, 1)
        cond_src = normalize(
            _resample_waveform(cond_src, cond_sr, decoder_sr)
        )
        cfm_wav = _to_mono_1d(cond_src).cpu()
    else:
        # Keep CFM at the decoder native rate (typically 24 kHz), not the Dream
        # source rate. Resample from the original file rate to avoid a lossy
        # 24k→16k→24k round-trip when Dream runs at 16 kHz.
        cfm_wav = _to_mono_1d(
            normalize(
                _resample_waveform(wav_native, in_sr, decoder_sr)
            )
        ).cpu()

    native_varlen = uses_native_varlen_restore(
        int(wav_source.numel()),
        sample_rate=source_sample_rate,
        max_seconds=chunk_seconds,
        variable_length=variable_length,
    )
    if native_varlen:
        parts, chunk_info = restore_waveforms_varlen(
            [wav_source],
            audio_backend=backend,
            model=model,
            source_sample_rate=source_sample_rate,
            cfm_wavs=[cfm_wav],
            steps=steps,
            temperature=temperature,
            prompt=prompt,
            decode_strategy=strategy,
            winner_segments=winner_segments,
        )
        wav_out = parts[0]
        restore_mode = "variable_length"
    else:
        wav_out, chunk_info = restore_waveform_chunked(
            wav_source,
            audio_backend=backend,
            model=model,
            source_sample_rate=source_sample_rate,
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
            chunk_batch_size=chunk_batch_size,
            steps=steps,
            temperature=temperature,
            prompt=prompt,
            decode_strategy=strategy,
            winner_segments=winner_segments,
            cfm_condition_wav=cfm_wav,
            cfm_condition_sample_rate=decoder_sr,
            variable_length=variable_length,
        )
        restore_mode = "variable_length_chunked" if variable_length else "fixed_length"
    if not torch.isfinite(wav_out).all():
        raise ValueError(f"Nonfinite restored audio: {degraded_path}")
    output_peak_before_guard = float(wav_out.abs().max())
    output_gain = min(1.0, 0.999 / max(output_peak_before_guard, 1e-8)) if output_peak_guard else 1.0
    wav_np = (wav_out * output_gain).numpy()
    out_sr = int(backend.decoder.sample_rate)
    sf.write(output_path, wav_np, out_sr, subtype="PCM_16")

    cap = int(round(chunk_seconds * source_sample_rate))
    hop = int(round((chunk_seconds - overlap_seconds) * source_sample_rate))
    starts = [0] if native_varlen else (
        _varlen_chunk_starts if variable_length else _chunk_starts
    )(int(wav_source.numel()), cap, hop)
    if len(starts) != len(model._capture_token_chunks):
        raise RuntimeError("Incomplete token capture: window count differs from token batches")

    return {
        "input_path": degraded_path,
        "output_path": output_path,
        "num_tokens": chunk_info["num_tokens"],
        "num_chunks": chunk_info["num_chunks"],
        "chunk_seconds": chunk_info["chunk_seconds"],
        "overlap_seconds": chunk_info["overlap_seconds"],
        "hop_seconds": chunk_info["hop_seconds"],
        "chunk_batch_size": chunk_info["chunk_batch_size"],
        "input_samples": chunk_info["input_samples"],
        "output_samples": int(wav_np.shape[-1]),
        "output_sample_rate": out_sr,
        "audio_backend": backend.name,
        "token_rate": float(backend.token_rate),
        "steps": int(steps),
        "temperature": float(temperature),
        "prompt": prompt,
        "decode_strategy": strategy,
        "winner_segments": chunk_info.get("winner_segments"),
        "cfm_condition_path": cfm_condition_path,
        "cfm_condition_override": bool(cfm_condition_path),
        "restore_mode": restore_mode,
        "noisy_normalization": noisy_normalization,
        "output_peak_guard": bool(output_peak_guard),
        "output_peak_before_guard": output_peak_before_guard,
        "output_gain": output_gain,
        "pred_token_ids": chunk_info.get("pred_token_ids"),
        "token_chunks": [
            {"start_sample": start, "valid_samples": min(cap, int(wav_source.numel()) - start),
             "sample_rate": source_sample_rate, "window_samples": cap if not native_varlen else int(wav_source.numel()),
             "token_ids": ids}
            for start, ids in zip(
                starts,
                model._capture_token_chunks,
            )
        ],
    }
