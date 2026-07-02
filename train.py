from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torchaudio.functional as AF
from accelerate import Accelerator
from torch.optim import AdamW


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROMPT_LIBRARY = PROJECT_ROOT / "online_degrade_pairs" / "prompt_library.json"
WAVTOKENIZER_ROOT_CANDIDATES = (
    PROJECT_ROOT / "third_party" / "wavtokenizer",
)
for path in (PROJECT_ROOT, *WAVTOKENIZER_ROOT_CANDIDATES):
    path_str = str(path)
    if path.exists() and path_str not in sys.path:
        sys.path.insert(0, path_str)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Enhance-Dream with online clean/degraded audio pairs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    data = parser.add_argument_group("data")
    data.add_argument("--clean-audio", nargs="+", required=True, help="Clean audio file(s) or directory/directories.")
    data.add_argument("--noise-audio", nargs="*", default=None, help="Optional noise file(s) or directory/directories.")
    data.add_argument("--rir-audio", nargs="*", default=None, help="Optional RIR file(s) or directory/directories.")
    data.add_argument("--sample-rate", type=int, default=48000, help="Source/condition sample rate used by the dataloader, degrader, and Mel encoder.")
    data.add_argument("--codec-sample-rate", type=int, default=24000, help="WavTokenizer target sample rate for clean code extraction.")
    data.add_argument("--seconds", type=float, default=4.0, help="Training crop duration in seconds.")
    data.add_argument("--audio-channels", type=int, default=1, choices=(1, 2))
    data.add_argument("--batch-size", type=int, default=2)
    data.add_argument("--num-workers", type=int, default=4)
    data.add_argument("--no-random-crop", action="store_true")
    data.add_argument("--no-normalize", action="store_true")
    data.add_argument("--no-pin-memory", action="store_true")
    data.add_argument("--keep-last-batch", action="store_true")
    data.add_argument("--prompt-library", default=str(DEFAULT_PROMPT_LIBRARY))
    data.add_argument("--prompt-dropout", type=float, default=0.1)
    data.add_argument("--prompt-generic-prob", type=float, default=0.1)
    data.add_argument("--prompt-alt-prob", type=float, default=0.25)
    data.add_argument("--prompt-professional-prob", type=float, default=0.2)
    data.add_argument("--prompt-scene-prob", type=float, default=0.7)
    data.add_argument("--no-text-prompt", action="store_true")

    degrade = parser.add_argument_group("online degradation")
    degrade.add_argument("--noise-prob", type=float, default=0.9)
    degrade.add_argument("--reverb-prob", type=float, default=0.5)
    degrade.add_argument("--clip-prob", type=float, default=0.5)
    degrade.add_argument("--lowpass-prob", type=float, default=0.25)
    degrade.add_argument("--downsample-prob", type=float, default=0.25)
    degrade.add_argument("--dynamic-eq-prob", type=float, default=0.5)
    degrade.add_argument("--snr-min", type=float, default=-5.0)
    degrade.add_argument("--snr-max", type=float, default=20.0)
    degrade.add_argument("--clip-min", type=float, default=0.06)
    degrade.add_argument("--clip-max", type=float, default=0.9)

    model = parser.add_argument_group("model")
    model.add_argument("--wavtokenizer-config", required=True)
    model.add_argument("--wavtokenizer-ckpt", required=True)
    model.add_argument("--wavtokenizer-bandwidth-id", type=int, default=0)
    model.add_argument("--dream-path", required=True)
    model.add_argument("--wavlm-path", default="microsoft/wavlm-base-plus")
    model.add_argument("--wavlm-sample-rate", type=int, default=16000)
    model.add_argument("--condition-mode", choices=("mel", "wavlm", "mel_wavlm"), default="mel_wavlm")
    model.add_argument("--semantic-backbone", choices=("wavlm", "spear", "none"), default="wavlm")
    model.add_argument("--fusion-mode", choices=("gated_mlp", "concat_mlp", "sum"), default="gated_mlp")
    model.add_argument("--mel-n-fft", type=int, default=2048)
    model.add_argument("--mel-hop-length", type=int, default=640)
    model.add_argument("--mel-n-mels", type=int, default=128)
    model.add_argument("--audio-codebook-size", type=int, default=4096)
    model.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    model.add_argument(
        "--train-mode",
        choices=("projector", "lora", "all"),
        default="lora",
        help="projector freezes Dream except embeddings/audio head and condition encoder; lora trains Dream with PEFT LoRA; all trains Dream except frozen feature extractors and the original text output head.",
    )
    model.add_argument("--gradient-checkpointing", action="store_true")
    model.add_argument("--lora-r", type=int, default=16)
    model.add_argument("--lora-alpha", type=int, default=32)
    model.add_argument("--lora-dropout", type=float, default=0.05)
    model.add_argument(
        "--lora-target-modules",
        default="all-linear",
        help="PEFT LoRA target_modules. Use 'all-linear' or a comma-separated list such as q_proj,v_proj.",
    )

    train = parser.add_argument_group("training")
    train.add_argument("--output-dir", default="runs/enhance_dream")
    train.add_argument("--run-name", default=None)
    train.add_argument("--resume", default=None, help="Path to a checkpoint produced by this script.")
    train.add_argument("--max-steps", type=int, default=1000)
    train.add_argument("--lr", type=float, default=1e-5)
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.95))
    train.add_argument("--grad-accum-steps", type=int, default=1)
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--mask-ratio-min", type=float, default=0.15)
    train.add_argument("--mask-ratio-max", type=float, default=0.95)
    train.add_argument("--mask-schedule", choices=("uniform", "cosine"), default="cosine")
    train.add_argument("--mask-pattern", choices=("random", "span", "mixed"), default="mixed")
    train.add_argument("--span-mask-min", type=int, default=5)
    train.add_argument("--span-mask-max", type=int, default=50)
    train.add_argument("--log-every", type=int, default=10)
    train.add_argument("--save-every", type=int, default=500)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train.add_argument("--compile", action="store_true")
    train.add_argument("--mixed-precision", choices=("no", "fp16", "bf16"), default="no")

    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def torch_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def _set_module_trainable(module: torch.nn.Module | None, trainable: bool) -> None:
    if module is None:
        return
    for param in module.parameters():
        param.requires_grad_(trainable)


def _enable_audio_io_params(model: torch.nn.Module) -> None:
    embeddings = model.model.get_input_embeddings()
    _set_module_trainable(embeddings, True)
    _set_module_trainable(model.audio_output_head, True)


def _enable_condition_encoder(model: torch.nn.Module) -> None:
    _set_module_trainable(model.condition_encoder, True)
    model.condition_encoder.freeze_feature_extractors()


def _freeze_text_output_head(model: torch.nn.Module) -> None:
    if hasattr(model.model, "get_output_embeddings"):
        output_embeddings = model.model.get_output_embeddings()
        _set_module_trainable(output_embeddings, False)


def _parse_lora_target_modules(value: str) -> str | list[str]:
    value = value.strip()
    if value == "all-linear":
        return value
    return [item.strip() for item in value.split(",") if item.strip()]


def apply_lora_to_dream(model: torch.nn.Module, args: argparse.Namespace) -> None:
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise RuntimeError(
            "LoRA training requires peft. Install it with `pip install peft` or reinstall requirements.txt."
        ) from exc

    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=_parse_lora_target_modules(args.lora_target_modules),
    )
    model.model = get_peft_model(model.model, config)


def freeze_for_train_mode(model: torch.nn.Module, train_mode: str, args: argparse.Namespace) -> None:
    _enable_condition_encoder(model)
    _set_module_trainable(model.audio_output_head, True)

    if train_mode == "all":
        _set_module_trainable(model.model, True)
        _enable_condition_encoder(model)
        _set_module_trainable(model.audio_output_head, True)
        _freeze_text_output_head(model)
        return

    _set_module_trainable(model.model, False)

    if train_mode == "lora":
        apply_lora_to_dream(model, args)

    _enable_condition_encoder(model)
    _enable_audio_io_params(model)
    _freeze_text_output_head(model)


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total, trainable


def make_wave_batch(batch_audio: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Convert [B, C, T] dataloader audio to [B, T] mono codec input."""
    if batch_audio.dim() == 3:
        batch_audio = batch_audio.mean(dim=1)
    elif batch_audio.dim() != 2:
        raise ValueError(f"Expected audio shaped [B, C, T] or [B, T], got {tuple(batch_audio.shape)}")
    return batch_audio.to(device=device, dtype=torch.float32, non_blocking=True)


def compute_loss(
    batch: dict[str, Any],
    codec,
    model: DreamAudioEnhancer,
    device: torch.device,
    source_sample_rate: int,
    mask_ratio_min: float,
    mask_ratio_max: float,
    mask_schedule: str,
    mask_pattern: str,
    span_mask_min: int,
    span_mask_max: int,
) -> torch.Tensor:
    from enhance_dream.diffusion_mask import sample_mask_ratio

    clean_source_audio = make_wave_batch(batch["clean"], codec.device)
    degraded_source_audio = make_wave_batch(batch["degraded"], device)

    if source_sample_rate != codec.sample_rate:
        clean_codec_audio = AF.resample(clean_source_audio, source_sample_rate, codec.sample_rate)
    else:
        clean_codec_audio = clean_source_audio

    with torch.no_grad():
        clean_codes = codec.encode_wav(clean_codec_audio)

    degraded_source_audio = degraded_source_audio.to(device)

    mask_ratio = sample_mask_ratio(
        min_ratio=mask_ratio_min,
        max_ratio=mask_ratio_max,
        schedule=mask_schedule,
    )

    loss, _ = model(
        source_audio=degraded_source_audio,
        clean_codes=clean_codes.to(device),
        source_sample_rate=source_sample_rate,
        prompts=batch.get("prompt"),
        mask_ratio=mask_ratio,
        mask_pattern=mask_pattern,
        span_mask_min=span_mask_min,
        span_mask_max=span_mask_max,
    )
    return loss


def trainable_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def load_trainable_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing = []
    params = dict(model.named_parameters())
    for name, value in state.items():
        if name not in params:
            missing.append(name)
            continue
        params[name].data.copy_(value.to(params[name].device, dtype=params[name].dtype))

    if missing:
        print(f"warning: skipped {len(missing)} checkpoint tensors that are not in the current model")


def save_checkpoint(
    output_dir: Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    accelerator: Accelerator,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"checkpoint_step_{step:08d}.pt"
    tmp_path = ckpt_path.with_suffix(".tmp")
    unwrapped_model = accelerator.unwrap_model(model)
    accelerator.save(
        {
            "step": step,
            "model_trainable": trainable_state_dict(unwrapped_model),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
        },
        tmp_path,
    )
    os.replace(tmp_path, ckpt_path)
    latest_path = output_dir / "latest.pt"
    accelerator.save({"path": str(ckpt_path), "step": step}, latest_path)
    return ckpt_path


def write_run_config(output_dir: Path, args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)


def main() -> None:
    args = parse_args()
    from enhance_dream.dream_audio_adapter import DreamAudioEnhancer
    from enhance_dream.wavtokenizer_codec import WavTokenizerCodec
    from online_degrade_pairs import AudioDegrader, create_pair_dataloader

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum_steps,
        mixed_precision=args.mixed_precision,
    )
    set_seed(args.seed + accelerator.process_index)

    run_name = args.run_name or time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / run_name
    if accelerator.is_main_process:
        write_run_config(output_dir, args)
    accelerator.wait_for_everyone()

    device = accelerator.device
    sample_size = int(round(args.sample_rate * args.seconds))

    degrader = AudioDegrader(
        sample_rate=args.sample_rate,
        audio_channels=args.audio_channels,
        noise_paths=args.noise_audio,
        rir_paths=args.rir_audio,
        noise_prob=args.noise_prob,
        reverb_prob=args.reverb_prob,
        clip_prob=args.clip_prob,
        lowpass_prob=args.lowpass_prob,
        downsample_prob=args.downsample_prob,
        dynamic_eq_prob=args.dynamic_eq_prob,
        snr_db_range=(args.snr_min, args.snr_max),
        clip_range=(args.clip_min, args.clip_max),
    )
    dataloader = create_pair_dataloader(
        audio_paths=args.clean_audio,
        sample_rate=args.sample_rate,
        sample_size=sample_size,
        batch_size=args.batch_size,
        degrader=degrader,
        audio_channels=args.audio_channels,
        random_crop=not args.no_random_crop,
        normalize=not args.no_normalize,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(not args.no_pin_memory) and device.type == "cuda",
        drop_last=not args.keep_last_batch,
        prompt_library=None if args.no_text_prompt else args.prompt_library,
        prompt_dropout=args.prompt_dropout,
        prompt_generic_prob=args.prompt_generic_prob,
        prompt_alt_prob=args.prompt_alt_prob,
        prompt_professional_prob=args.prompt_professional_prob,
        prompt_scene_prob=args.prompt_scene_prob,
    )
    if len(dataloader) == 0:
        raise RuntimeError("Dataloader is empty. Check --clean-audio, --batch-size, and --keep-last-batch.")

    codec = WavTokenizerCodec(
        config_path=args.wavtokenizer_config,
        ckpt_path=args.wavtokenizer_ckpt,
        device=str(device),
        sample_rate=args.codec_sample_rate,
        bandwidth_id=args.wavtokenizer_bandwidth_id,
    )

    model = DreamAudioEnhancer(
        dream_path=args.dream_path,
        wavlm_path=args.wavlm_path,
        wavlm_sample_rate=args.wavlm_sample_rate,
        audio_codebook_size=args.audio_codebook_size,
        condition_mode=args.condition_mode,
        semantic_backbone=args.semantic_backbone,
        fusion_mode=args.fusion_mode,
        sample_rate=args.sample_rate,
        mel_n_fft=args.mel_n_fft,
        mel_hop_length=args.mel_hop_length,
        mel_n_mels=args.mel_n_mels,
        torch_dtype=torch_dtype(args.dtype),
        device_map=None,
    ).to(device)

    if args.gradient_checkpointing and hasattr(model.model, "gradient_checkpointing_enable"):
        model.model.gradient_checkpointing_enable()

    freeze_for_train_mode(model, args.train_mode, args)
    if args.compile:
        model = torch.compile(model)

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters. Check --train-mode and model setup.")

    optimizer = AdamW(
        trainable_params,
        lr=args.lr,
        betas=tuple(args.betas),
        weight_decay=args.weight_decay,
    )

    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        load_trainable_state(model, checkpoint["model_trainable"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        accelerator.print(f"resumed from {args.resume} at step {start_step}")

    total_params, trainable_count = count_parameters(model)

    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    trainable_params = [param for param in model.parameters() if param.requires_grad]

    accelerator.print(
        f"training start | distributed={accelerator.num_processes} processes | device={device} | "
        f"dataset_items={len(dataloader.dataset)} | per_device_batch={args.batch_size} | "
        f"global_batch={args.batch_size * accelerator.num_processes * args.grad_accum_steps} | "
        f"sample_size={sample_size} | source_sr={args.sample_rate} | codec_sr={args.codec_sample_rate} | "
        f"condition={args.condition_mode}/{args.semantic_backbone}/{args.fusion_mode} | mask={args.mask_pattern} | "
        f"text_prompt={not args.no_text_prompt} | prompt_alt={args.prompt_alt_prob} | "
        f"prompt_professional={args.prompt_professional_prob} | prompt_scene={args.prompt_scene_prob} | "
        f"trainable={trainable_count:,}/{total_params:,}"
    )

    model.train()
    step = start_step
    running_loss = 0.0
    running_count = 0
    last_log_time = time.time()
    optimizer.zero_grad(set_to_none=True)

    while step < args.max_steps:
        for batch in dataloader:
            with accelerator.accumulate(model):
                loss = compute_loss(
                    batch=batch,
                    codec=codec,
                    model=model,
                    device=device,
                    source_sample_rate=args.sample_rate,
                    mask_ratio_min=args.mask_ratio_min,
                    mask_ratio_max=args.mask_ratio_max,
                    mask_schedule=args.mask_schedule,
                    mask_pattern=args.mask_pattern,
                    span_mask_min=args.span_mask_min,
                    span_mask_max=args.span_mask_max,
                )

                accelerator.backward(loss)
                gathered_loss = accelerator.gather(loss.detach()).mean()
                running_loss += float(gathered_loss.cpu())
                running_count += 1

                if accelerator.sync_gradients:
                    if args.max_grad_norm > 0:
                        accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    step += 1
                    if step % args.log_every == 0 or step == 1:
                        elapsed = max(1e-6, time.time() - last_log_time)
                        avg_loss = running_loss / max(1, running_count)
                        accelerator.print(
                            f"step={step} loss={avg_loss:.4f} "
                            f"steps_per_sec={args.log_every / elapsed:.3f}"
                        )
                        running_loss = 0.0
                        running_count = 0
                        last_log_time = time.time()

                    if args.save_every > 0 and step % args.save_every == 0:
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            ckpt_path = save_checkpoint(output_dir, step, model, optimizer, args, accelerator)
                            accelerator.print(f"saved checkpoint: {ckpt_path}")
                        accelerator.wait_for_everyone()

                    if step >= args.max_steps:
                        break

        if len(dataloader) == 0:
            raise RuntimeError("Dataloader is empty. Check --clean-audio, --batch-size, and --keep-last-batch.")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        ckpt_path = save_checkpoint(output_dir, step, model, optimizer, args, accelerator)
        accelerator.print(f"training done | final checkpoint: {ckpt_path}")
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
