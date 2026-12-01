from __future__ import annotations

import json
import math
import random
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch

from enhance_dream.device import ensure_npu_imported, is_accelerator_device, set_rng_state
ensure_npu_imported()
import torchaudio.functional as AF
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from torch.optim import AdamW

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import train as dream_train
from enhance_ar.config import build_native_audio_ar, parse_args
from enhance_ar.model import NativeAudioAR


def freeze_native_ar(model: NativeAudioAR) -> None:
    for param in model.parameters():
        param.requires_grad_(True)
    model.condition_encoder.freeze_feature_extractors()


def compute_loss_and_metrics(
    batch: dict[str, Any],
    codec,
    model: torch.nn.Module,
    device: torch.device,
    source_sample_rate: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    clean_source_audio = dream_train.make_wave_batch(batch["clean"], codec.device)
    degraded_source_audio = dream_train.make_wave_batch(batch["degraded"], device)
    source_lengths = batch.get("valid_lengths")
    se_valid_lengths = (
        None if source_lengths is None else source_lengths.to(device=codec.device, dtype=torch.long)
    )
    codec_valid_lengths = se_valid_lengths
    if source_sample_rate != codec.sample_rate:
        clean_codec_audio = AF.resample(clean_source_audio, source_sample_rate, codec.sample_rate)
        if se_valid_lengths is not None:
            codec_valid_lengths = torch.clamp(
                (
                    se_valid_lengths.float()
                    * float(codec.sample_rate)
                    / float(source_sample_rate)
                ).round().long(),
                min=1,
                max=clean_codec_audio.shape[-1],
            )
    else:
        clean_codec_audio = clean_source_audio

    with torch.no_grad():
        if codec_valid_lengths is None:
            clean_codes = codec.encode_wav(clean_codec_audio)
            code_lengths = None
        else:
            clean_codes, code_lengths = codec.encode_wav_with_lengths(
                clean_codec_audio,
                sample_rate=codec.sample_rate,
                valid_lengths=codec_valid_lengths,
            )

    loss, diagnostics = model(
        source_audio=degraded_source_audio.to(device),
        clean_codes=clean_codes.to(device),
        source_sample_rate=source_sample_rate,
        code_lengths=None if code_lengths is None else code_lengths.to(device),
        valid_lengths=None if se_valid_lengths is None else se_valid_lengths.to(device),
    )
    metrics = {
        "token_acc": float(diagnostics["token_acc"]),
        "top5_acc": float(diagnostics["top5_acc"]),
        "prediction_mode_fraction": float(diagnostics.get("prediction_mode_fraction", 0.0)),
        "ntp_tokens": float(diagnostics.get("ntp_tokens", diagnostics.get("masked_tokens", 0.0))),
        "perplexity": float(diagnostics.get("perplexity", float("nan"))),
        "nonfinite_logits": float(diagnostics.get("nonfinite_logits", 0.0)),
        "prediction_entropy": float(diagnostics.get("prediction_entropy", float("nan"))),
        "sequence_length": float(diagnostics.get("sequence_length", float("nan"))),
    }
    if source_lengths is not None:
        metrics["valid_wav_seconds_mean"] = float(source_lengths.float().mean().cpu()) / float(
            max(1, source_sample_rate)
        )
        metrics["valid_wav_seconds_max"] = float(source_lengths.float().max().cpu()) / float(
            max(1, source_sample_rate)
        )
    if code_lengths is not None:
        metrics["code_length_mean"] = float(code_lengths.float().mean().cpu())
        metrics["code_length_max"] = float(code_lengths.float().max().cpu())
    sample_losses = [float(value) for value in diagnostics.get("per_sample_loss", [])]
    if sample_losses:
        metrics["ce_se"] = sum(sample_losses) / len(sample_losses)
        infos = batch.get("degrade_info") or []
        if len(infos) == len(sample_losses):
            clean_like = [value for value, info in zip(sample_losses, infos) if not info.get("applied")]
            degraded = [value for value, info in zip(sample_losses, infos) if info.get("applied")]
            if clean_like:
                metrics["ce_clean_like"] = sum(clean_like) / len(clean_like)
            if degraded:
                metrics["ce_degraded"] = sum(degraded) / len(degraded)
            for effect in ("codec", "packet_loss", "microphone"):
                selected = [
                    value for value, info in zip(sample_losses, infos) if effect in info.get("applied", [])
                ]
                if selected:
                    metrics[f"ce_{effect}"] = sum(selected) / len(selected)
    return loss, metrics


@torch.no_grad()
def run_validation(accelerator, dataloader, codec, model, device, args) -> dict[str, float]:
    if dataloader is None:
        return {}
    model.eval()
    losses = []
    accs = []
    top5_accs = []
    ppls = []
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= args.valid_batches:
            break
        loss, metrics = compute_loss_and_metrics(
            batch=batch,
            codec=codec,
            model=model,
            device=device,
            source_sample_rate=args.sample_rate,
        )
        losses.append(accelerator.gather(loss.detach()).mean())
        accs.append(torch.tensor(metrics["token_acc"], device=device))
        top5_accs.append(torch.tensor(metrics["top5_acc"], device=device))
        if math.isfinite(metrics.get("perplexity", float("nan"))):
            ppls.append(torch.tensor(metrics["perplexity"], device=device))
    model.train()
    if not losses:
        return {}
    result = {
        "valid/loss": float(torch.stack(losses).mean().cpu()),
        "valid/token_acc": float(accelerator.gather(torch.stack(accs)).mean().cpu()),
        "valid/top5_acc": float(accelerator.gather(torch.stack(top5_accs)).mean().cpu()),
    }
    if ppls:
        result["valid/perplexity"] = float(accelerator.gather(torch.stack(ppls)).mean().cpu())
    return result


def build_ar_run_metadata(args, output_dir, run_name, sample_size, dataloader, degrader, model, total_params, trainable_count, accelerator, scan_audio_files):
    metadata = dream_train.build_run_metadata(
        args=args,
        output_dir=output_dir,
        run_name=run_name,
        sample_size=sample_size,
        dataloader=dataloader,
        degrader=degrader,
        model=model,
        total_params=total_params,
        trainable_count=trainable_count,
        accelerator=accelerator,
        scan_audio_files=scan_audio_files,
    )
    metadata["training"]["model_arch"] = "native_audio_ar"
    metadata["training"]["generation_mode"] = "autoregressive"
    metadata["models"]["native_config"] = None
    metadata["models"]["ar_config"] = {
        "hidden_size": args.ar_hidden_size,
        "num_layers": args.ar_num_layers,
        "num_attention_heads": args.ar_num_attention_heads,
        "num_key_value_heads": args.ar_num_key_value_heads,
        "intermediate_size": args.ar_intermediate_size,
        "max_position_embeddings": args.ar_max_position_embeddings,
    }
    return metadata


def main() -> None:
    args = parse_args()
    from enhance_dream.audio_backend import build_audio_backend
    from online_degrade_pairs import build_degrader, build_weighted_file_pool, create_pair_dataloader
    from online_degrade_pairs.audio_file_dataset import scan_audio_files

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum_steps,
        mixed_precision=args.mixed_precision,
        log_with=None if args.report_to == "none" else args.report_to,
        kwargs_handlers=[
            InitProcessGroupKwargs(timeout=timedelta(minutes=args.ddp_timeout_minutes)),
        ],
    )
    stage = dream_train.StageTimer(accelerator)
    stage.log(
        f"process initialized | rank={accelerator.process_index}/{accelerator.num_processes} "
        f"device={accelerator.device} ddp_timeout={args.ddp_timeout_minutes}min"
    )
    dream_train.set_seed(args.seed)
    if accelerator.device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError(
            "CUDA is not available. Pass --allow-cpu for tiny Native AR debugging."
        )

    run_name = args.run_name or time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / run_name
    stage.log(f"run setup | run_name={run_name} output_dir={output_dir}")
    if accelerator.is_main_process:
        dream_train.write_run_config(output_dir, args)
    accelerator.wait_for_everyone()
    dream_train.init_trackers(accelerator, args, output_dir)

    device = accelerator.device
    sample_size = int(round(args.sample_rate * args.seconds))
    stage.log("building online degrader and noise/RIR asset pools")
    noise_pool = None
    rir_pool = None
    if args.noise_sources:
        noise_pool = build_weighted_file_pool(args.noise_sources, filter_rir_names=False)
        stage.log(f"noise pool | sources={noise_pool.num_sources} files={len(noise_pool):,}")
    if args.rir_sources:
        rir_pool = build_weighted_file_pool(args.rir_sources, filter_rir_names=True)
        stage.log(f"rir pool | sources={rir_pool.num_sources} files={len(rir_pool):,}")
    degrader = build_degrader(args, noise_pool=noise_pool, rir_pool=rir_pool, deterministic=False)

    dataloader = create_pair_dataloader(
        audio_paths=None if args.clean_sources else args.clean_audio,
        clean_sources=args.clean_sources,
        samples_per_epoch=args.samples_per_epoch,
        sample_rate=args.sample_rate,
        sample_size=sample_size,
        batch_size=args.batch_size,
        degrader=degrader,
        audio_channels=args.audio_channels,
        random_crop=not args.no_random_crop,
        normalize=not args.no_normalize,
        variable_length=bool(args.variable_length),
        length_bucketing=bool(args.length_bucketing),
        length_bucket_boundaries_sec=args.length_bucket_boundaries_sec,
        duration_index_dir=args.duration_index_dir if args.length_bucketing else None,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(not args.no_pin_memory) and is_accelerator_device(device) and device.type == "cuda",
        drop_last=not args.keep_last_batch,
        prompt_library=None,
    )
    if len(dataloader) == 0:
        raise RuntimeError("Dataloader is empty. Check clean data config, --batch-size, and --keep-last-batch.")

    valid_dataloader = None
    if args.valid_clean_audio and args.valid_every > 0:
        valid_degrader = build_degrader(args, noise_pool=noise_pool, rir_pool=rir_pool, deterministic=True)
        valid_dataloader = create_pair_dataloader(
            audio_paths=args.valid_clean_audio,
            sample_rate=args.sample_rate,
            sample_size=sample_size,
            batch_size=args.valid_batch_size or args.batch_size,
            degrader=valid_degrader,
            audio_channels=args.audio_channels,
            random_crop=False,
            normalize=not args.no_normalize,
            variable_length=bool(args.variable_length),
            shuffle=False,
            num_workers=args.valid_num_workers,
            pin_memory=(not args.no_pin_memory) and is_accelerator_device(device) and device.type == "cuda",
            drop_last=False,
            prompt_library=None,
        )

    from enhance_dream.audio_backend import assert_compatible_audio_backend, audio_backend_identity

    backend_name = str(getattr(args, "audio_backend", "wavtokenizer") or "wavtokenizer").strip().lower()
    if backend_name == "s3_sense":
        args.sense_load_decoder = False
    args.device = str(device)
    audio_backend = build_audio_backend(args)
    codec = audio_backend.tokenizer
    identity = audio_backend_identity(args, backend=audio_backend)
    for key, value in identity.items():
        setattr(args, key, value)
    if accelerator.is_main_process:
        dream_train.write_run_config(output_dir, args)

    dream_train.set_seed(args.seed)
    model = build_native_audio_ar(args).to(device)
    if args.gradient_checkpointing and hasattr(model.llama, "gradient_checkpointing_enable"):
        model.llama.gradient_checkpointing_enable()
        stage.log("gradient checkpointing enabled")
    freeze_native_ar(model)
    if args.trainable_param_dtype == "float32":
        dream_train.cast_trainable_parameters(model, torch.float32)

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters.")
    optimizer = AdamW(
        trainable_params,
        lr=args.lr,
        betas=tuple(args.betas),
        weight_decay=args.weight_decay,
        foreach=args.optimizer_foreach,
    )

    start_step = 0
    if args.resume:
        checkpoint, resume_path = dream_train.load_resume_checkpoint(args.resume)
        ckpt_identity = checkpoint.get("audio_backend") or checkpoint.get("args")
        assert_compatible_audio_backend(ckpt_identity, args, context=f"resume from {resume_path}")
        dream_train.load_trainable_state(model, checkpoint["model_trainable"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        rng_state = checkpoint.get("rng_state")
        if rng_state:
            random.setstate(rng_state["python"])
            set_rng_state(rng_state)
        accelerator.print(f"resumed from {resume_path} at step {start_step}")
    dream_train.set_optimizer_lr(optimizer, dream_train.learning_rate_for_step(args, start_step))

    total_params, trainable_count = dream_train.count_parameters(model)
    dream_train.assert_parameter_budget(args, trainable_count)
    if accelerator.is_main_process:
        run_metadata = build_ar_run_metadata(
            args, output_dir, run_name, sample_size, dataloader, degrader, model,
            total_params, trainable_count, accelerator, scan_audio_files,
        )
        dream_train.write_run_metadata(output_dir, run_metadata)
        with (output_dir / "parameter_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(run_metadata.get("parameters", {}), handle, indent=2, sort_keys=True)
    else:
        run_metadata = {"parameters": {"trainable_ratio": trainable_count / total_params if total_params else 0.0}}

    if valid_dataloader is not None:
        model, optimizer, dataloader, valid_dataloader = accelerator.prepare(
            model, optimizer, dataloader, valid_dataloader
        )
    else:
        model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    dream_train.set_seed(args.seed + accelerator.process_index)
    trainable_params = [param for param in model.parameters() if param.requires_grad]

    accelerator.print(
        f"training start | native_audio_ar | run_name={run_name} | "
        f"device={device} | trainable={trainable_count:,}/{total_params:,} | "
        f"variable_length={bool(args.variable_length)}"
    )
    model.train()
    step = start_step
    last_saved_step = None
    running_loss = 0.0
    running_metric_sums: dict[str, float] = {}
    running_metric_counts: dict[str, int] = {}
    running_count = 0
    last_log_time = time.time()
    optimizer.zero_grad(set_to_none=True)

    while step < args.max_steps:
        for batch in dataloader:
            with accelerator.accumulate(model):
                loss, loss_metrics = compute_loss_and_metrics(
                    batch=batch,
                    codec=codec,
                    model=model,
                    device=device,
                    source_sample_rate=args.sample_rate,
                )
                batch_metrics = {**loss_metrics, **dream_train.degradation_batch_metrics(batch)}
                accelerator.backward(loss)
                running_loss += float(loss.detach().float().cpu())
                for key, value in batch_metrics.items():
                    if isinstance(value, float) and math.isfinite(value):
                        running_metric_sums[key] = running_metric_sums.get(key, 0.0) + value
                        running_metric_counts[key] = running_metric_counts.get(key, 0) + 1
                running_count += 1
                if accelerator.sync_gradients:
                    grad_norm_value = None
                    if args.max_grad_norm > 0:
                        grad_norm = accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                        if grad_norm is not None:
                            grad_norm_value = float(grad_norm.detach().float().cpu())
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    dream_train.set_optimizer_lr(optimizer, dream_train.learning_rate_for_step(args, step))
                    if step % args.log_every == 0 or step == 1:
                        elapsed = max(1e-6, time.time() - last_log_time)
                        avg_loss = running_loss / max(1, running_count)
                        avg_metrics = {
                            key: value / max(1, running_metric_counts.get(key, 0))
                            for key, value in running_metric_sums.items()
                        }
                        log_payload = {
                            "train/loss": avg_loss,
                            "train/lr": optimizer.param_groups[0]["lr"],
                            "train/micro_batches_per_sec": running_count / elapsed,
                            "train/token_acc": avg_metrics.get("token_acc", 0.0),
                            "train/top5_acc": avg_metrics.get("top5_acc", 0.0),
                            "train/perplexity": avg_metrics.get("perplexity", float("nan")),
                            "train/ntp_tokens": avg_metrics.get("ntp_tokens", 0.0),
                            "train/nonfinite_logits": avg_metrics.get("nonfinite_logits", 0.0),
                        }
                        log_payload.update(dream_train.wavlm_layer_weight_metrics(model))
                        for key, value in avg_metrics.items():
                            if key.startswith("degrade/") or key.startswith("ce_"):
                                log_payload[f"train/{key}"] = value
                        if grad_norm_value is not None:
                            log_payload["train/grad_norm"] = grad_norm_value
                        accelerator.print(
                            f"step={step} loss={avg_loss:.4f} "
                            f"acc={log_payload['train/token_acc']:.4f} "
                            f"ppl={log_payload['train/perplexity']:.2f} "
                            f"lr={log_payload['train/lr']:.2e}"
                        )
                        accelerator.log(log_payload, step=step)
                        running_loss = 0.0
                        running_metric_sums = {}
                        running_metric_counts = {}
                        running_count = 0
                        last_log_time = time.time()
                    if valid_dataloader is not None and args.valid_every > 0 and step % args.valid_every == 0:
                        valid_metrics = run_validation(
                            accelerator, valid_dataloader, codec, model, device, args
                        )
                        if valid_metrics:
                            accelerator.print(
                                f"valid step={step} loss={valid_metrics['valid/loss']:.4f} "
                                f"acc={valid_metrics['valid/token_acc']:.4f}"
                            )
                            accelerator.log(valid_metrics, step=step)
                    from urgent_validation.queue import due as urgent_validation_due
                    if (args.save_every > 0 and step % args.save_every == 0) or urgent_validation_due(step):
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            ckpt_path = dream_train.save_checkpoint(
                                output_dir, step, model, optimizer, args, accelerator
                            )
                            accelerator.print(f"saved checkpoint: {ckpt_path}")
                            last_saved_step = step
                        accelerator.wait_for_everyone()
                    if step >= args.max_steps:
                        break
        if len(dataloader) == 0:
            raise RuntimeError("Dataloader is empty.")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        ckpt_path = output_dir / f"checkpoint_step_{step:08d}.pt"
        if last_saved_step != step:
            ckpt_path = dream_train.save_checkpoint(output_dir, step, model, optimizer, args, accelerator)
        accelerator.print(f"training done | final checkpoint: {ckpt_path}")
    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
