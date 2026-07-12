#!/usr/bin/env python3
"""Overfit one fixed restoration pair and export before/after listening samples."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import soundfile as sf
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from enhance_dream.dream_audio_adapter import shift_logits_for_next_token
from enhance_dream.diffusion_mask import sample_mask_ratio
from online_degrade_pairs.audio_file_dataset import convert_channels, load_audio
from scripts.eval_gsr import load_model_and_codec, load_train_args, metrics_for_pair, restore_one
from train import trainable_state_dict


DEFAULT_CHECKPOINT = Path(
    "/root/autodl-fs/1_WORK/Dream_GSR/runs/"
    "mel_wavlm50_transformer_instruct_wavlmlarge_lora_48k/checkpoint_step_00080000.pt"
)
DEFAULT_MANIFEST = Path(
    "/root/autodl-fs/1_WORK/Dream_GSR/evals/80k_step64_20items/manifest.jsonl"
)
DEFAULT_OUTPUT = Path("/root/autodl-fs/1_WORK/Dream_GSR/overfit_shift_fp32_one_sample")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "train_5090_plus.yaml"))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--sample-index", type=int, default=1, help="One-based manifest row index.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--inference-steps", type=int, default=32)
    parser.add_argument("--mask-training", choices=("full", "mixed"), default="full")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def read_manifest_row(path: Path, one_based_index: int) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not 1 <= one_based_index <= len(rows):
        raise IndexError(f"sample-index must be in [1, {len(rows)}], got {one_based_index}")
    return rows[one_based_index - 1]


@torch.no_grad()
def full_mask_metrics(model, source_audio, clean_codes, sample_rate: int, prompt: str) -> dict[str, float]:
    model.eval()
    packed = model.pack_training_batch(
        source_audio=source_audio,
        clean_codes=clean_codes,
        source_sample_rate=sample_rate,
        prompts=[prompt],
        mask_ratio=1.0,
        mask_pattern="random",
    )
    logits, _ = model.forward_audio_logits(
        packed.inputs_embeds,
        packed.attention_mask,
        packed.position_ids,
    )
    logits = shift_logits_for_next_token(logits)[packed.target_mask].float()
    labels = packed.labels[packed.target_mask]
    predictions = logits.argmax(dim=-1)
    top5 = logits.topk(5, dim=-1).indices.eq(labels.unsqueeze(-1)).any(dim=-1)
    counts = torch.bincount(labels, minlength=model.audio_codebook_size)
    dominant = int(counts.argmax())
    non_dominant = labels.ne(dominant)
    correct = predictions.eq(labels)
    return {
        "loss": float(torch.nn.functional.cross_entropy(logits, labels).cpu()),
        "top1_acc": float(correct.float().mean().cpu()),
        "top5_acc": float(top5.float().mean().cpu()),
        "non_dominant_top1_acc": float(correct[non_dominant].float().mean().cpu()),
        "non_dominant_top5_acc": float(top5[non_dominant].float().mean().cpu()),
        "prediction_mode_fraction": float(
            torch.bincount(predictions, minlength=model.audio_codebook_size).max().float().div(predictions.numel()).cpu()
        ),
        "target_dominant_code": dominant,
        "target_dominant_fraction": float(counts.max().float().div(labels.numel()).cpu()),
        "target_tokens": int(labels.numel()),
    }


def save_codec_oracle(codec, clean_path: Path, output_path: Path) -> None:
    with torch.inference_mode():
        clean = codec.load_wav(str(clean_path))
        reconstructed = codec.decode_codes(codec.encode_wav(clean)).detach().cpu().squeeze().numpy()
    sf.write(output_path, reconstructed, codec.sample_rate, subtype="PCM_16")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    row = read_manifest_row(Path(args.manifest).expanduser(), args.sample_index)
    clean_path = Path(row["clean_path"])
    degraded_path = Path(row["degraded_path"])
    prompt = str(row["prompt"])

    train_args = load_train_args(args.config)
    if train_args.trainable_param_dtype != "float32":
        raise ValueError("The overfit sanity test requires trainable_param_dtype: float32")

    model, codec, resolved_checkpoint = load_model_and_codec(train_args, args.checkpoint, args.device)
    device = torch.device(args.device)
    clean_codes = codec.encode_wav(codec.load_wav(str(clean_path))).to(device)
    degraded, degraded_sr = load_audio(degraded_path)
    degraded = convert_channels(degraded, 1)
    degraded = codec.convert_audio(degraded, degraded_sr, train_args.sample_rate, 1).to(device)

    copied_clean = output_dir / "01_clean_48k.wav"
    copied_degraded = output_dir / "02_degraded_48k.wav"
    codec_oracle = output_dir / "03_codec_oracle_24k.wav"
    before_audio = output_dir / "04_before_overfit_24k.wav"
    after_audio = output_dir / "05_after_overfit_24k.wav"
    after_onepass_audio = output_dir / "06_after_overfit_onepass_24k.wav"
    shutil.copy2(clean_path, copied_clean)
    shutil.copy2(degraded_path, copied_degraded)
    save_codec_oracle(codec, clean_path, codec_oracle)

    before_token_metrics = full_mask_metrics(
        model, degraded, clean_codes, train_args.sample_rate, prompt
    )
    restore_one(
        degraded_path, clean_path, before_audio, codec, model,
        train_args.sample_rate, args.inference_steps, 0.0, prompt,
    )

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    model.train()
    history = []
    start = time.time()
    for step in range(1, args.steps + 1):
        if args.mask_training == "full":
            mask_ratio = 1.0
        elif step % 10 == 0:
            mask_ratio = 1.0
        else:
            mask_ratio = sample_mask_ratio(
                train_args.mask_ratio_min,
                train_args.mask_ratio_max,
                train_args.mask_schedule,
            )
        optimizer.zero_grad(set_to_none=True)
        loss, diagnostics = model(
            source_audio=degraded,
            clean_codes=clean_codes,
            source_sample_rate=train_args.sample_rate,
            prompts=[prompt],
            mask_ratio=mask_ratio,
            mask_pattern=train_args.mask_pattern,
            span_mask_min=train_args.span_mask_min,
            span_mask_max=train_args.span_mask_max,
        )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, train_args.max_grad_norm)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            record = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "top1_acc": diagnostics["token_acc"],
                "top5_acc": diagnostics["top5_acc"],
                "prediction_mode_fraction": diagnostics["prediction_mode_fraction"],
                "mask_ratio": mask_ratio,
                "grad_norm": float(grad_norm.detach().float().cpu()),
                "elapsed_sec": time.time() - start,
            }
            history.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)

    after_token_metrics = full_mask_metrics(
        model, degraded, clean_codes, train_args.sample_rate, prompt
    )
    restore_one(
        degraded_path, clean_path, after_audio, codec, model,
        train_args.sample_rate, args.inference_steps, 0.0, prompt,
    )
    restore_one(
        degraded_path, clean_path, after_onepass_audio, codec, model,
        train_args.sample_rate, 1, 0.0, prompt,
    )

    checkpoint_path = output_dir / "overfit_trainable.pt"
    torch.save(
        {
            "step": args.steps,
            "model_trainable": trainable_state_dict(model),
            "source_checkpoint": str(resolved_checkpoint),
            "args": vars(args),
        },
        checkpoint_path,
    )
    report = {
        "config": args.config,
        "source_checkpoint": str(resolved_checkpoint),
        "sample": row,
        "settings": {
            "steps": args.steps,
            "lr": args.lr,
            "inference_steps": args.inference_steps,
            "mask_training": args.mask_training,
            "trainable_param_dtype": train_args.trainable_param_dtype,
        },
        "before_token_metrics": before_token_metrics,
        "after_token_metrics": after_token_metrics,
        "audio_metrics": {
            "degraded": metrics_for_pair(copied_clean, copied_degraded, train_args.sample_rate, False),
            "codec_oracle": metrics_for_pair(copied_clean, codec_oracle, train_args.sample_rate, False),
            "before_overfit": metrics_for_pair(copied_clean, before_audio, train_args.sample_rate, False),
            "after_overfit": metrics_for_pair(copied_clean, after_audio, train_args.sample_rate, False),
            "after_overfit_onepass": metrics_for_pair(
                copied_clean, after_onepass_audio, train_args.sample_rate, False
            ),
        },
        "history": history,
        "elapsed_sec": time.time() - start,
        "files": {
            "clean": str(copied_clean),
            "degraded": str(copied_degraded),
            "codec_oracle": str(codec_oracle),
            "before_overfit": str(before_audio),
            "after_overfit": str(after_audio),
            "after_overfit_onepass": str(after_onepass_audio),
            "checkpoint": str(checkpoint_path),
        },
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"done: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
