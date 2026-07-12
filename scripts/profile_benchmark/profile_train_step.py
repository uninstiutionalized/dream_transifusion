#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import mean, median

import torch
import torchaudio.functional as AF
from torch.optim import AdamW


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from enhance_dream.diffusion_mask import sample_mask_ratio
from enhance_dream.dream_audio_adapter import DreamAudioEnhancer
from enhance_dream.wavtokenizer_codec import WavTokenizerCodec
from online_degrade_pairs import AudioDegrader, create_pair_dataloader
from train import (
    _build_parser,
    _load_config_defaults,
    count_parameters,
    freeze_for_train_mode,
    make_wave_batch,
    set_seed,
    torch_dtype,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile single-GPU Dream-GSR training step stage timings.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "train_5090_fast.yaml"))
    parser.add_argument("--steps", type=int, default=1, help="Measured optimizer steps.")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--include-dataloader-build", action="store_true")
    return parser


def load_train_args(config_path: str):
    parser = _build_parser()
    defaults = _load_config_defaults(config_path, parser)
    if defaults:
        parser.set_defaults(**defaults)
    return parser.parse_args(["--config", config_path, "--report-to", "none"])


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Timer:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.records: dict[str, list[float]] = defaultdict(list)

    def measure(self, name: str):
        timer = self

        class Context:
            def __enter__(self):
                sync(timer.device)
                self.start = time.perf_counter()
                return self

            def __exit__(self, exc_type, exc, tb):
                sync(timer.device)
                timer.records[name].append(time.perf_counter() - self.start)

        return Context()

    def add_cpu(self, name: str, elapsed: float) -> None:
        self.records[name].append(elapsed)

    def summary_lines(self) -> list[str]:
        lines = []
        for name, values in sorted(self.records.items()):
            if not values:
                continue
            total = sum(values)
            lines.append(
                f"{name:24s} count={len(values):3d} "
                f"mean={mean(values):8.3f}s median={median(values):8.3f}s total={total:8.3f}s"
            )
        return lines


def main() -> None:
    profile_args = build_parser().parse_args()
    train_args = load_train_args(profile_args.config)

    if profile_args.batch_size is not None:
        train_args.batch_size = profile_args.batch_size
    if profile_args.grad_accum_steps is not None:
        train_args.grad_accum_steps = profile_args.grad_accum_steps
    if profile_args.num_workers is not None:
        train_args.num_workers = profile_args.num_workers
    if profile_args.seconds is not None:
        train_args.seconds = profile_args.seconds
    if profile_args.no_pin_memory:
        train_args.no_pin_memory = True

    device = torch.device(profile_args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    set_seed(train_args.seed)
    if train_args.filelist_cache_dir:
        os.environ["DREAM_GSR_FILELIST_CACHE_DIR"] = train_args.filelist_cache_dir
    if train_args.refresh_filelist_cache:
        os.environ["DREAM_GSR_REFRESH_FILELIST_CACHE"] = "1"

    sample_size = int(round(train_args.sample_rate * train_args.seconds))
    total_steps = profile_args.warmup_steps + profile_args.steps
    total_micro_batches = total_steps * train_args.grad_accum_steps

    print("Dream-GSR single-GPU training step profile")
    print(f"  config: {profile_args.config}")
    print(f"  device: {device}")
    print(
        f"  batch_size: {train_args.batch_size} | grad_accum_steps: {train_args.grad_accum_steps} | "
        f"measured_steps: {profile_args.steps} | warmup_steps: {profile_args.warmup_steps}"
    )
    print(
        f"  seconds: {train_args.seconds:g} | sample_rate: {train_args.sample_rate} | "
        f"sample_size: {sample_size}"
    )

    build_start = time.perf_counter()
    degrader = AudioDegrader(
        sample_rate=train_args.sample_rate,
        audio_channels=train_args.audio_channels,
        noise_paths=train_args.noise_audio,
        rir_paths=train_args.rir_audio,
        noise_prob=train_args.noise_prob,
        reverb_prob=train_args.reverb_prob,
        clip_prob=train_args.clip_prob,
        lowpass_prob=train_args.lowpass_prob,
        downsample_prob=train_args.downsample_prob,
        dynamic_eq_prob=train_args.dynamic_eq_prob,
        snr_db_range=(train_args.snr_min, train_args.snr_max),
        clip_range=(train_args.clip_min, train_args.clip_max),
    )
    dataloader = create_pair_dataloader(
        audio_paths=train_args.clean_audio,
        sample_rate=train_args.sample_rate,
        sample_size=sample_size,
        batch_size=train_args.batch_size,
        degrader=degrader,
        audio_channels=train_args.audio_channels,
        random_crop=not train_args.no_random_crop,
        normalize=not train_args.no_normalize,
        shuffle=True,
        num_workers=train_args.num_workers,
        pin_memory=(not train_args.no_pin_memory) and device.type == "cuda",
        drop_last=not train_args.keep_last_batch,
        prompt_library=None if train_args.no_text_prompt else train_args.prompt_library,
        prompt_dropout=train_args.prompt_dropout,
        prompt_generic_prob=train_args.prompt_generic_prob,
        prompt_alt_prob=train_args.prompt_alt_prob,
        prompt_professional_prob=train_args.prompt_professional_prob,
        prompt_scene_prob=train_args.prompt_scene_prob,
    )
    dataloader_build_sec = time.perf_counter() - build_start
    print(
        f"  dataloader: dataset_items={len(dataloader.dataset):,} batches_per_epoch={len(dataloader):,} "
        f"build_sec={dataloader_build_sec:.3f}"
    )

    print("  loading WavTokenizer...")
    load_start = time.perf_counter()
    codec = WavTokenizerCodec(
        config_path=train_args.wavtokenizer_config,
        ckpt_path=train_args.wavtokenizer_ckpt,
        device=str(device),
        sample_rate=train_args.codec_sample_rate,
        bandwidth_id=train_args.wavtokenizer_bandwidth_id,
    )
    print(f"  WavTokenizer ready in {time.perf_counter() - load_start:.1f}s")

    print("  loading Dream/WavLM...")
    load_start = time.perf_counter()
    model = DreamAudioEnhancer(
        dream_path=train_args.dream_path,
        wavlm_path=train_args.wavlm_path,
        wavlm_sample_rate=train_args.wavlm_sample_rate,
        audio_codebook_size=train_args.audio_codebook_size,
        condition_mode=train_args.condition_mode,
        semantic_backbone=train_args.semantic_backbone,
        fusion_mode=train_args.fusion_mode,
        condition_time_mode=train_args.condition_time_mode,
        condition_rate_hz=train_args.condition_rate_hz,
        fusion_hidden_size=train_args.fusion_hidden_size,
        fusion_num_layers=train_args.fusion_num_layers,
        fusion_num_heads=train_args.fusion_num_heads,
        fusion_ffn_size=train_args.fusion_ffn_size,
        condition_dropout=train_args.condition_dropout,
        sample_rate=train_args.sample_rate,
        mel_n_fft=train_args.mel_n_fft,
        mel_hop_length=train_args.mel_hop_length,
        mel_n_mels=train_args.mel_n_mels,
        torch_dtype=torch_dtype(train_args.dtype),
        device_map=None,
    ).to(device)
    if train_args.gradient_checkpointing and hasattr(model.model, "gradient_checkpointing_enable"):
        model.model.gradient_checkpointing_enable()
    freeze_for_train_mode(model, train_args.train_mode, train_args)
    total_params, trainable_params_count = count_parameters(model)
    print(
        f"  model ready in {time.perf_counter() - load_start:.1f}s | "
        f"trainable={trainable_params_count:,}/{total_params:,}"
    )

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = AdamW(
        trainable_params,
        lr=train_args.lr,
        betas=tuple(train_args.betas),
        weight_decay=train_args.weight_decay,
        foreach=train_args.optimizer_foreach,
    )

    timer = Timer(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    iterator = iter(dataloader)
    measured_losses: list[float] = []
    measured_step_times: list[float] = []

    print("  entering profiled loop")
    for step_idx in range(total_steps):
        measured = step_idx >= profile_args.warmup_steps
        step_start = time.perf_counter()
        if measured:
            print(f"\noptimizer_step {step_idx - profile_args.warmup_steps + 1}/{profile_args.steps}")

        for accum_idx in range(train_args.grad_accum_steps):
            fetch_start = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(dataloader)
                batch = next(iterator)
            fetch_elapsed = time.perf_counter() - fetch_start
            if measured:
                timer.add_cpu("fetch_batch", fetch_elapsed)

            with timer.measure("prepare_degraded") if measured else nullcontext():
                degraded_source_audio = make_wave_batch(batch["degraded"], device)

            with timer.measure("codec_encode") if measured else nullcontext():
                clean_source_audio = make_wave_batch(batch["clean"], codec.device)
                if train_args.sample_rate != codec.sample_rate:
                    clean_codec_audio = AF.resample(clean_source_audio, train_args.sample_rate, codec.sample_rate)
                else:
                    clean_codec_audio = clean_source_audio
                with torch.no_grad():
                    clean_codes = codec.encode_wav(clean_codec_audio)

            mask_ratio = sample_mask_ratio(
                min_ratio=train_args.mask_ratio_min,
                max_ratio=train_args.mask_ratio_max,
                schedule=train_args.mask_schedule,
            )

            with timer.measure("pack_condition") if measured else nullcontext():
                packed = model.pack_training_batch(
                    source_audio=degraded_source_audio,
                    clean_codes=clean_codes.to(device),
                    source_sample_rate=train_args.sample_rate,
                    prompts=batch.get("prompt"),
                    mask_ratio=mask_ratio,
                    mask_pattern=train_args.mask_pattern,
                    span_mask_min=train_args.span_mask_min,
                    span_mask_max=train_args.span_mask_max,
                )

            with timer.measure("dream_forward_loss") if measured else nullcontext():
                audio_logits, _ = model.forward_audio_logits(
                    inputs_embeds=packed.inputs_embeds,
                    attention_mask=packed.attention_mask,
                    position_ids=packed.position_ids,
                )
                from enhance_dream.dream_audio_adapter import shift_logits_for_next_token
                aligned_logits = shift_logits_for_next_token(audio_logits)
                loss = torch.nn.functional.cross_entropy(
                    aligned_logits.float().reshape(-1, aligned_logits.shape[-1]),
                    packed.labels.reshape(-1),
                    ignore_index=-100,
                )
                loss = loss / train_args.grad_accum_steps

            if measured:
                with timer.measure("backward"):
                    loss.backward()
            else:
                loss.backward()

            if measured:
                measured_losses.append(float(loss.detach().cpu()) * train_args.grad_accum_steps)
                print(
                    f"  micro {accum_idx + 1}/{train_args.grad_accum_steps}: "
                    f"fetch={fetch_elapsed:.3f}s loss={measured_losses[-1]:.4f}"
                )

        if train_args.max_grad_norm > 0:
            if measured:
                with timer.measure("clip_grad"):
                    torch.nn.utils.clip_grad_norm_(trainable_params, train_args.max_grad_norm)
            else:
                torch.nn.utils.clip_grad_norm_(trainable_params, train_args.max_grad_norm)

        if measured:
            with timer.measure("optimizer_step"):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        else:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        sync(device)
        step_elapsed = time.perf_counter() - step_start
        if measured:
            measured_step_times.append(step_elapsed)
            print(f"  optimizer step wall time: {step_elapsed:.3f}s")

    print("\nSummary")
    if measured_step_times:
        print(
            f"optimizer_step_wall    count={len(measured_step_times):3d} "
            f"mean={mean(measured_step_times):8.3f}s median={median(measured_step_times):8.3f}s "
            f"total={sum(measured_step_times):8.3f}s"
        )
    for line in timer.summary_lines():
        print(line)
    if measured_losses:
        print(f"loss mean={mean(measured_losses):.4f} median={median(measured_losses):.4f}")


if __name__ == "__main__":
    main()
