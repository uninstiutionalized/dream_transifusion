# enhance_dream/train_step_demo.py

from __future__ import annotations

import torch
from torch.optim import AdamW

from enhance_dream.wavtokenizer_codec import WavTokenizerCodec
from enhance_dream.dream_audio_adapter import DreamAudioEnhancer
from enhance_dream.diffusion_mask import sample_mask_ratio
from enhance_dream.device import resolve_device


def freeze_dream_except_audio_tokens_and_lora_placeholder(model: DreamAudioEnhancer):
    """
    最小实验建议：
    - WavLM/SPEAR 等 feature extractor 冻结
    - Mel encoder / semantic projector / fusion encoder 可训练
    - Dream backbone 冻结，先训练新增 embedding 和 audio head
    - 更合理的是在 train.py 里使用 PEFT LoRA
    """
    for p in model.model.parameters():
        p.requires_grad_(False)

    for p in model.condition_encoder.parameters():
        p.requires_grad_(True)
    model.condition_encoder.freeze_feature_extractors()

    emb = model.model.get_input_embeddings()
    for p in emb.parameters():
        p.requires_grad_(True)

    for p in model.audio_output_head.parameters():
        p.requires_grad_(True)


def training_step(
    batch: dict,
    codec: WavTokenizerCodec,
    model: DreamAudioEnhancer,
    source_sample_rate: int = 48000,
):
    """
    Expected batch:
        batch["audio"]  -> clean waveform, [B, T]
        batch["source"] -> degraded waveform, [B, T]

    If your stable_audio_tools batch stores degraded audio in metadata/info:
        source_audio = batch["metadata"]["source"]
    then adjust this function only.
    """
    clean_audio = batch["audio"].to(codec.device)
    source_audio = batch["source"].to(model.device)
    if source_sample_rate != codec.sample_rate:
        clean_audio = torch.nn.functional.interpolate(
            clean_audio.unsqueeze(1),
            size=int(round(clean_audio.shape[-1] * codec.sample_rate / source_sample_rate)),
            mode="linear",
            align_corners=False,
        ).squeeze(1)

    with torch.no_grad():
        clean_codes = codec.encode_wav(clean_audio)      # [B, L]

    mask_ratio = sample_mask_ratio(min_ratio=0.15, max_ratio=0.95, schedule="cosine")

    loss, out = model.forward_loss(
        source_audio=source_audio.to(model.device),
        clean_codes=clean_codes.to(model.device),
        source_sample_rate=source_sample_rate,
        mask_ratio=mask_ratio,
        mask_pattern="mixed",
    )

    return loss


def demo_train_loop(
    dataloader,
    wavtokenizer_config: str,
    wavtokenizer_ckpt: str,
    dream_path: str,
    lr: float = 1e-5,
    max_steps: int = 1000,
):
    codec = WavTokenizerCodec(
        config_path=wavtokenizer_config,
        ckpt_path=wavtokenizer_ckpt,
        device=resolve_device("auto"),
        sample_rate=24000,
    )

    model = DreamAudioEnhancer(
        dream_path=dream_path,
        wavlm_path="microsoft/wavlm-base-plus",
        wavlm_sample_rate=16000,
        audio_codebook_size=4096,
        torch_dtype=torch.bfloat16,
        device_map=None,
    ).to(resolve_device("auto"))

    freeze_dream_except_audio_tokens_and_lora_placeholder(model)

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )

    model.train()

    step = 0
    while step < max_steps:
        for batch in dataloader:
            optimizer.zero_grad(set_to_none=True)

            loss = training_step(batch, codec, model)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=1.0,
            )

            optimizer.step()

            if step % 10 == 0:
                print(f"step={step} loss={loss.item():.4f}")

            step += 1
            if step >= max_steps:
                break
