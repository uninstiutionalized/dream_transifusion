# enhance_dream/infer_demo.py

from __future__ import annotations

import torch
import torchaudio

from enhance_dream.wavtokenizer_codec import WavTokenizerCodec
from enhance_dream.dream_audio_adapter import DreamAudioEnhancer, COND_START, COND_END, TEXT_START, TEXT_END, TGT_START, TGT_END, TASK_RESTORE, shift_logits_for_next_token


@torch.no_grad()
def enhance_one_file(
    degraded_path: str,
    output_path: str,
    codec: WavTokenizerCodec,
    model: DreamAudioEnhancer,
    steps: int = 32,
    temperature: float = 1.0,
    target_num_tokens: int | None = None,
    source_sample_rate: int = 48000,
    prompt: str = "Restore the speech and make it sound clean and natural.",
):
    model.eval()

    wav_codec = codec.load_wav(degraded_path)
    if target_num_tokens is None:
        # This is only used to determine output token length; condition features are aligned to it.
        target_num_tokens = codec.encode_wav(wav_codec).shape[1]
    L = target_num_tokens

    wav_source, in_sr = torchaudio.load(degraded_path)
    wav_source = codec.convert_audio(wav_source, in_sr, source_sample_rate, 1).to(model.device)
    condition_embeds = model.encode_condition(wav_source, sample_rate=source_sample_rate, target_len=L)

    task = model._special_embeds(TASK_RESTORE, 1, model.device)
    text_start = model._special_embeds(TEXT_START, 1, model.device)
    prompt_embeds, _ = model._prompt_embeds([prompt], 1, model.device)
    text_end = model._special_embeds(TEXT_END, 1, model.device)
    cond_start = model._special_embeds(COND_START, 1, model.device)
    cond_end = model._special_embeds(COND_END, 1, model.device)
    tgt_start = model._special_embeds(TGT_START, 1, model.device)
    tgt_end = model._special_embeds(TGT_END, 1, model.device)

    target = torch.full((1, L), model.mask_token_id, dtype=torch.long, device=model.device)

    # Initial sequence:
    # [TASK] [TEXT_START] prompt [TEXT_END] [COND_START] fused condition embeddings [COND_END] [TGT_START] all mask [TGT_END]
    prefix = torch.cat([task, text_start, prompt_embeds, text_end, cond_start, condition_embeds, cond_end, tgt_start], dim=1)
    suffix = tgt_end

    for s in range(steps):
        target_embeds = model._embed_ids(target)
        inputs_embeds = torch.cat([prefix, target_embeds, suffix], dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.bool, device=model.device)
        position_ids = torch.arange(inputs_embeds.shape[1], device=model.device).unsqueeze(0)

        audio_logits, _ = model.forward_audio_logits(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        audio_logits = shift_logits_for_next_token(audio_logits)

        tgt_offset = prefix.shape[1]
        audio_logits = audio_logits[:, tgt_offset:tgt_offset + L, :]  # [1, L, 4096]

        if temperature <= 0:
            pred_codes = audio_logits.argmax(dim=-1)
        else:
            probs = torch.softmax(audio_logits.float() / temperature, dim=-1)
            pred_codes = torch.multinomial(
                probs.view(-1, probs.shape[-1]),
                num_samples=1,
            ).view(1, L)

        pred_lm_ids = model.audio_codes_to_lm_ids(pred_codes)

        still_mask = target.eq(model.mask_token_id)

        # Simple remasking schedule:
        # fill more positions as step increases.
        previous_total = int(L * s / steps)
        next_total = int(L * (s + 1) / steps)
        num_to_fill = max(1, next_total - previous_total)

        masked_indices = still_mask[0].nonzero(as_tuple=False).view(-1)
        if masked_indices.numel() == 0:
            break

        # Confidence = max probability among audio tokens.
        confidence = torch.softmax(audio_logits.float(), dim=-1).max(dim=-1).values[0]
        candidate_conf = confidence[masked_indices]
        chosen = masked_indices[torch.topk(candidate_conf, k=min(num_to_fill, masked_indices.numel())).indices]

        target[0, chosen] = pred_lm_ids[0, chosen]

    # Fill any remaining masks in final pass.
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
        audio_logits = shift_logits_for_next_token(audio_logits)

        tgt_offset = prefix.shape[1]
        audio_logits = audio_logits[:, tgt_offset:tgt_offset + L, :]
        pred_codes = audio_logits.argmax(dim=-1)
        pred_lm_ids = model.audio_codes_to_lm_ids(pred_codes)

        mask = target.eq(model.mask_token_id)
        target[mask] = pred_lm_ids[mask]

    pred_codes = model.lm_ids_to_audio_codes(target)
    enhanced = codec.decode_codes(pred_codes)

    torchaudio.save(
        output_path,
        enhanced.detach().cpu(),
        sample_rate=codec.sample_rate,
        encoding="PCM_S",
        bits_per_sample=16,
    )
