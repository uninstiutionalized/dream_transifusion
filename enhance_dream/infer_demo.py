# enhance_dream/infer_demo.py

from __future__ import annotations

import torch
import torch.nn.functional as F
import soundfile as sf

from enhance_dream.wavtokenizer_codec import WavTokenizerCodec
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


@torch.no_grad()
def restore_codes(
    model: DreamAudioEnhancer,
    condition_embeds: torch.Tensor,
    target_num_tokens: int,
    *,
    steps: int = 32,
    temperature: float = 0.0,
    prompt: str = "Restore the speech and make it sound clean and natural.",
) -> torch.LongTensor:
    """
    Iterative masked-token restoration.

    Sequence layout matches training ``pack_training_batch``:
    [TASK] [TEXT_START] prompt [TEXT_END] [COND_START] condition [COND_END]
    [TGT_START] masked target tokens [TGT_END]

    Starts from a fully masked target (as in ``mask_full_prob`` training) and
    fills high-confidence positions over ``steps`` remasking iterations.
    """
    model.eval()
    L = int(target_num_tokens)
    if condition_embeds.dim() != 3 or condition_embeds.shape[0] != 1:
        raise ValueError(f"Expected condition_embeds [1, Ls, H], got {tuple(condition_embeds.shape)}")

    task = model._special_embeds(TASK_RESTORE, 1, model.device)
    text_start = model._special_embeds(TEXT_START, 1, model.device)
    prompt_embeds, _ = model._prompt_embeds([prompt], 1, model.device)
    text_end = model._special_embeds(TEXT_END, 1, model.device)
    cond_start = model._special_embeds(COND_START, 1, model.device)
    cond_end = model._special_embeds(COND_END, 1, model.device)
    tgt_start = model._special_embeds(TGT_START, 1, model.device)
    tgt_end = model._special_embeds(TGT_END, 1, model.device)

    target = torch.full((1, L), model.mask_token_id, dtype=torch.long, device=model.device)
    prefix = torch.cat(
        [task, text_start, prompt_embeds, text_end, cond_start, condition_embeds, cond_end, tgt_start],
        dim=1,
    )
    suffix = tgt_end

    for s in range(steps):
        target_embeds = model._embed_ids(target)
        inputs_embeds = torch.cat([prefix, target_embeds, suffix], dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.bool, device=model.device)
        # No prompt padding here, so arange matches training cumsum positions.
        position_ids = torch.arange(inputs_embeds.shape[1], device=model.device).unsqueeze(0)

        audio_logits, _ = model.forward_audio_logits(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        audio_logits = _align_logits(model, audio_logits)

        tgt_offset = prefix.shape[1]
        audio_logits = audio_logits[:, tgt_offset : tgt_offset + L, :]

        if temperature is None or temperature <= 0:
            pred_codes = audio_logits.argmax(dim=-1)
        else:
            probs = torch.softmax(audio_logits.float() / temperature, dim=-1)
            pred_codes = torch.multinomial(
                probs.view(-1, probs.shape[-1]),
                num_samples=1,
            ).view(1, L)

        pred_lm_ids = model.audio_codes_to_lm_ids(pred_codes)
        still_mask = target.eq(model.mask_token_id)

        # Linear remasking schedule: newly filled count grows with step index.
        previous_total = int(L * s / steps)
        next_total = int(L * (s + 1) / steps)
        num_to_fill = max(1, next_total - previous_total)

        masked_indices = still_mask[0].nonzero(as_tuple=False).view(-1)
        if masked_indices.numel() == 0:
            break

        confidence = torch.softmax(audio_logits.float(), dim=-1).max(dim=-1).values[0]
        candidate_conf = confidence[masked_indices]
        chosen = masked_indices[torch.topk(candidate_conf, k=min(num_to_fill, masked_indices.numel())).indices]
        target[0, chosen] = pred_lm_ids[0, chosen]

    if target.eq(model.mask_token_id).any():
        target_embeds = model._embed_ids(target)
        inputs_embeds = torch.cat([prefix, target_embeds, suffix], dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.bool, device=model.device)
        position_ids = torch.arange(inputs_embeds.shape[1], device=model.device).unsqueeze(0)

        audio_logits, _ = model.forward_audio_logits(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        audio_logits = _align_logits(model, audio_logits)
        tgt_offset = prefix.shape[1]
        audio_logits = audio_logits[:, tgt_offset : tgt_offset + L, :]
        pred_codes = audio_logits.argmax(dim=-1)
        pred_lm_ids = model.audio_codes_to_lm_ids(pred_codes)
        mask = target.eq(model.mask_token_id)
        target[mask] = pred_lm_ids[mask]

    return model.lm_ids_to_audio_codes(target)


@torch.no_grad()
def restore_waveform_chunk(
    wav_source: torch.Tensor,
    *,
    codec: WavTokenizerCodec,
    model: DreamAudioEnhancer,
    source_sample_rate: int,
    steps: int = 32,
    temperature: float = 0.0,
    prompt: str = "Restore the speech and make it sound clean and natural.",
) -> tuple[torch.Tensor, int]:
    """
    Restore one fixed-length waveform chunk (training-style).

    Args:
        wav_source: mono waveform ``[T]`` or ``[1, T]`` at ``source_sample_rate``.
            Prefer a chunk whose duration matches training ``seconds``.

    Returns:
        ``(restored_wav, num_tokens)`` where ``restored_wav`` is mono ``[T_out]``
        on CPU at ``codec.sample_rate``.
    """
    model.eval()
    wav_source = _to_mono_1d(wav_source).to(device=model.device, dtype=torch.float32)

    if source_sample_rate != codec.sample_rate:
        wav_codec = codec.convert_audio(
            wav_source.unsqueeze(0),
            source_sample_rate,
            codec.sample_rate,
            1,
        ).squeeze(0)
    else:
        wav_codec = wav_source

    codes = codec.encode_wav(wav_codec.unsqueeze(0))
    L = int(codes.shape[1])
    condition_embeds = model.encode_condition(
        wav_source.unsqueeze(0),
        sample_rate=source_sample_rate,
        target_len=L,
    )
    pred_codes = restore_codes(
        model,
        condition_embeds,
        L,
        steps=steps,
        temperature=temperature,
        prompt=prompt,
    )
    enhanced = codec.decode_codes(pred_codes)
    return _to_mono_1d(enhanced.detach().cpu().float()), L


def _chunk_starts(num_samples: int, chunk_samples: int, hop_samples: int) -> list[int]:
    """Sliding-window starts; final window is end-aligned when the utterance is long enough."""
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


@torch.no_grad()
def restore_waveform_chunked(
    wav_source: torch.Tensor,
    *,
    codec: WavTokenizerCodec,
    model: DreamAudioEnhancer,
    source_sample_rate: int,
    chunk_seconds: float = 3.0,
    overlap_seconds: float = 1.0,
    steps: int = 32,
    temperature: float = 0.0,
    prompt: str = "Restore the speech and make it sound clean and natural.",
) -> tuple[torch.Tensor, dict]:
    """
    Restore a variable-length waveform with fixed training-sized chunks.

    Default: 3.0 s windows with 1.0 s overlap (hop = 2.0 s). Each window matches
    the training crop length; overlapping regions are linearly crossfaded when
    stitching. Short final/only windows are zero-padded to the full chunk length
    (same as training ``pad_crop``), restored, then trimmed to the valid region.
    """
    if chunk_seconds <= 0:
        raise ValueError(f"chunk_seconds must be positive, got {chunk_seconds}")
    if overlap_seconds < 0:
        raise ValueError(f"overlap_seconds must be >= 0, got {overlap_seconds}")
    if overlap_seconds >= chunk_seconds:
        raise ValueError(
            f"overlap_seconds ({overlap_seconds}) must be smaller than chunk_seconds ({chunk_seconds})"
        )

    wav_source = _to_mono_1d(wav_source).to(dtype=torch.float32)
    chunk_samples = int(round(source_sample_rate * float(chunk_seconds)))
    overlap_samples = int(round(source_sample_rate * float(overlap_seconds)))
    hop_samples = chunk_samples - overlap_samples
    if chunk_samples <= 0 or hop_samples <= 0:
        raise ValueError(
            f"Invalid chunk/hop samples: chunk={chunk_samples}, hop={hop_samples}, "
            f"sr={source_sample_rate}"
        )
    if source_sample_rate != codec.sample_rate:
        raise ValueError(
            "Chunked overlap stitch currently requires source_sample_rate == codec.sample_rate "
            f"(got source={source_sample_rate}, codec={codec.sample_rate})"
        )

    total = int(wav_source.numel())
    starts = _chunk_starts(total, chunk_samples, hop_samples)
    restored_parts: list[torch.Tensor] = []
    token_counts: list[int] = []

    for start in starts:
        end = min(start + chunk_samples, total)
        valid = end - start
        chunk = wav_source[start:end]
        if valid < chunk_samples:
            chunk = F.pad(chunk, (0, chunk_samples - valid))

        restored, num_tokens = restore_waveform_chunk(
            chunk,
            codec=codec,
            model=model,
            source_sample_rate=source_sample_rate,
            steps=steps,
            temperature=temperature,
            prompt=prompt,
        )
        restored_parts.append(_fit_restored_length(restored, valid))
        token_counts.append(num_tokens)

    wav_out = _stitch_chunks_with_crossfade(restored_parts, starts, total)
    info = {
        "chunk_seconds": float(chunk_seconds),
        "overlap_seconds": float(overlap_seconds),
        "hop_seconds": float(hop_samples) / float(source_sample_rate),
        "chunk_samples": int(chunk_samples),
        "overlap_samples": int(overlap_samples),
        "hop_samples": int(hop_samples),
        "num_chunks": len(starts),
        "input_samples": total,
        "num_tokens": int(sum(token_counts)),
    }
    return wav_out, info


@torch.no_grad()
def enhance_one_file(
    degraded_path: str,
    output_path: str,
    codec: WavTokenizerCodec,
    model: DreamAudioEnhancer,
    steps: int = 32,
    temperature: float = 0.0,
    source_sample_rate: int = 24000,
    chunk_seconds: float = 3.0,
    overlap_seconds: float = 1.0,
    prompt: str = "Restore the speech and make it sound clean and natural.",
) -> dict:
    """
    Restore one degraded audio file with fixed ``chunk_seconds`` windows.

    ``source_sample_rate`` / ``chunk_seconds`` should match training
    ``sample_rate`` / ``seconds`` (24 kHz / 3.0 s in current configs).
    Default ``overlap_seconds=1.0`` yields a 2.0 s hop with linear crossfade.
    """
    model.eval()

    wav_source, in_sr = load_audio(degraded_path)
    wav_source = convert_channels(wav_source, 1)
    wav_source = codec.convert_audio(wav_source, in_sr, source_sample_rate, 1)
    wav_source = _to_mono_1d(wav_source).cpu()

    wav_out, chunk_info = restore_waveform_chunked(
        wav_source,
        codec=codec,
        model=model,
        source_sample_rate=source_sample_rate,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
        steps=steps,
        temperature=temperature,
        prompt=prompt,
    )
    wav_np = wav_out.numpy()
    sf.write(output_path, wav_np, codec.sample_rate, subtype="PCM_16")

    return {
        "input_path": degraded_path,
        "output_path": output_path,
        "num_tokens": chunk_info["num_tokens"],
        "num_chunks": chunk_info["num_chunks"],
        "chunk_seconds": chunk_info["chunk_seconds"],
        "overlap_seconds": chunk_info["overlap_seconds"],
        "hop_seconds": chunk_info["hop_seconds"],
        "input_samples": chunk_info["input_samples"],
        "output_samples": int(wav_np.shape[-1]),
        "output_sample_rate": int(codec.sample_rate),
        "steps": int(steps),
        "temperature": float(temperature),
        "prompt": prompt,
    }
