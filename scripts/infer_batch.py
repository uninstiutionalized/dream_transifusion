#!/usr/bin/env python3
"""Batch speech restoration inference for Dream-GSR checkpoints.

Loads a training run's config + trainable checkpoint the same way ``train.py``
does (build enhancer → apply LoRA/train mode → load ``model_trainable``), then
runs iterative masked-token restoration over a directory of noisy files.

Example (single big GPU, e.g. A800 80GB):
  python scripts/infer_batch.py \\
    --run-dir runs/train_en+mls_lora_24k \\
    --input-dir /path/to/blind_noisy \\
    --output-dir outputs/urgent2026_track1_blind_noisy \\
    --limit 2 --device cuda:0

Example (small GPUs, e.g. 2x RTX 2080 Ti 11GB — shard the ~14GB Dream base
across all visible GPUs, fully on GPU, no CPU offload):
  CUDA_VISIBLE_DEVICES=1,3 python scripts/infer_batch.py \\
    --run-dir runs/train_en+mls_lora_24k \\
    --input-dir /path/to/blind_noisy \\
    --output-dir outputs/urgent2026_track1_blind_noisy \\
    --device-map auto --device cuda:0 --limit 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from online_degrade_pairs.audio_file_dataset import DEFAULT_AUDIO_EXTS, scan_audio_files

from enhance_dream.inference import enhance_one_file
from enhance_dream.wavtokenizer_codec import WavTokenizerCodec
from train import (
    build_enhancer,
    cast_trainable_parameters,
    freeze_for_train_mode,
    load_resume_checkpoint,
    load_trainable_state,
    set_seed,
    torch_dtype,
)


DEFAULT_PROMPT = "Restore the speech and make it sound clean and natural."


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Training run directory containing config.json and latest.pt / checkpoint_step_*.pt.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint path. Defaults to <run-dir>/latest.pt.",
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of degraded/noisy audio files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for restored WAV files + manifest.")
    parser.add_argument("--steps", type=int, default=32, help="Number of iterative remasking steps.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature. <=0 uses greedy argmax (recommended for eval).",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Text restoration instruction.")
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=None,
        help="Fixed restore chunk length in seconds. Defaults to run config ``seconds`` (training crop).",
    )
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=1.0,
        help="Overlap between adjacent chunks in seconds (linear crossfade). Use 0 for no overlap.",
    )
    parser.add_argument(
        "--chunk-batch-size",
        type=int,
        default=4,
        help="Restore this many equal-length chunks together. Higher is faster when GPU memory allows; OOM falls back by splitting.",
    )
    parser.add_argument("--limit", type=int, default=0, help="If >0, only process the first N files (sorted by name).")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--device-map",
        default="none",
        choices=("none", "auto"),
        help=(
            "Model placement. 'none' loads the whole enhancer onto --device "
            "(requires a GPU big enough for the ~14GB Dream-7B bf16 base, e.g. A800 80GB). "
            "'auto' shards the base across all visible GPUs with accelerate.device_map "
            "(fully on GPU, no CPU offload) and keeps adapter modules on --device -- "
            "use on small-GPU nodes like 2x RTX 2080 Ti 11GB."
        ),
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed. Defaults to run config seed.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files whose output WAV already exists.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-generate even if output exists (overrides --skip-existing).",
    )
    parser.add_argument(
        "--output-ext",
        default=".wav",
        choices=(".wav", ".flac"),
        help="Output audio container. Sample rate follows the WavTokenizer codec (24 kHz).",
    )
    return parser.parse_args()


def _namespace_from_run_config(config_path: Path) -> argparse.Namespace:
    with config_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = json.load(f)
    # Drop training-only fields that may confuse downstream helpers if absent from Namespace usage.
    return argparse.Namespace(**raw)


def _resolve_repo_path(path_like: str | Path) -> str:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return str(path)
    candidate = (REPO_ROOT / path).resolve()
    if candidate.exists():
        return str(candidate)
    cwd_candidate = path.resolve()
    if cwd_candidate.exists():
        return str(cwd_candidate)
    return str(path)


def _prepare_model(
    args_ns: argparse.Namespace,
    checkpoint_path: Path,
    device: torch.device,
    device_map: str = "none",
):
    for key in ("wavtokenizer_config", "wavtokenizer_ckpt", "dream_path", "wavlm_path"):
        value = getattr(args_ns, key, None)
        if value:
            setattr(args_ns, key, _resolve_repo_path(value))

    codec = WavTokenizerCodec(
        config_path=args_ns.wavtokenizer_config,
        ckpt_path=args_ns.wavtokenizer_ckpt,
        device=str(device),
        sample_rate=int(args_ns.codec_sample_rate),
        bandwidth_id=int(args_ns.wavtokenizer_bandwidth_id),
    )

    if device_map == "auto":
        # Shard the ~14GB (bf16) Dream base across all visible GPUs via accelerate.
        # Adapter modules (condition encoder / audio I/O) are created after the
        # device_map dispatch, so place them explicitly on --device.
        model = build_enhancer(args_ns, device_map="auto")
        model.audio_input_embeddings.to(device)
        model.custom_input_embeddings.to(device)
        model.audio_output_head.to(device)
        model.condition_encoder.to(device)
    else:
        model = build_enhancer(args_ns).to(device)
    freeze_for_train_mode(model, args_ns.train_mode, args_ns)
    if getattr(args_ns, "trainable_param_dtype", "float32") == "float32":
        cast_trainable_parameters(model, torch.float32)

    checkpoint, resolved_ckpt = load_resume_checkpoint(checkpoint_path)
    load_trainable_state(model, checkpoint["model_trainable"])
    model.eval()

    step = int(checkpoint.get("step", -1))
    return codec, model, resolved_ckpt, step


def main() -> None:
    cli = _parse_args()
    run_dir = cli.run_dir.expanduser().resolve()
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing run config: {config_path}")

    checkpoint_path = cli.checkpoint or (run_dir / "latest.pt")
    checkpoint_path = checkpoint_path.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    input_dir = cli.input_dir.expanduser().resolve()
    output_dir = cli.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    args_ns = _namespace_from_run_config(config_path)
    # Ensure dtype helper sees a string (config.json stores "bfloat16").
    _ = torch_dtype(args_ns.dtype)

    device = torch.device(cli.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    seed = cli.seed if cli.seed is not None else int(getattr(args_ns, "seed", 42))
    set_seed(seed)

    files = scan_audio_files(input_dir, exts=DEFAULT_AUDIO_EXTS)
    files = sorted(files)
    if cli.limit and cli.limit > 0:
        files = files[: cli.limit]
    if not files:
        raise FileNotFoundError(f"No audio files found under {input_dir}")

    print(
        f"loading model from run={run_dir} checkpoint={checkpoint_path} "
        f"device={device} files={len(files)}",
        flush=True,
    )
    t0 = time.time()
    codec, model, resolved_ckpt, ckpt_step = _prepare_model(
        args_ns, checkpoint_path, device, device_map=cli.device_map
    )
    source_sample_rate = int(args_ns.sample_rate)
    chunk_seconds = float(cli.chunk_seconds if cli.chunk_seconds is not None else getattr(args_ns, "seconds", 3.0))
    overlap_seconds = float(cli.overlap_seconds)
    chunk_batch_size = int(cli.chunk_batch_size)
    print(
        f"model ready in {time.time() - t0:.1f}s | resolved_ckpt={resolved_ckpt} step={ckpt_step} "
        f"arch={args_ns.model_arch} sample_rate={source_sample_rate} "
        f"chunk_seconds={chunk_seconds} overlap_seconds={overlap_seconds} "
        f"chunk_batch_size={chunk_batch_size}",
        flush=True,
    )

    manifest_path = output_dir / "manifest.jsonl"
    meta_path = output_dir / "inference_meta.json"
    meta = {
        "run_dir": str(run_dir),
        "config": str(config_path),
        "checkpoint": str(resolved_ckpt),
        "checkpoint_step": ckpt_step,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "steps": cli.steps,
        "temperature": cli.temperature,
        "prompt": cli.prompt,
        "chunk_seconds": chunk_seconds,
        "overlap_seconds": overlap_seconds,
        "chunk_batch_size": chunk_batch_size,
        "source_sample_rate": source_sample_rate,
        "codec_sample_rate": int(args_ns.codec_sample_rate),
        "model_arch": args_ns.model_arch,
        "seed": seed,
        "device": str(device),
        "num_files": len(files),
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    done = 0
    skipped = 0
    failed: list[dict[str, str]] = []
    rows: list[dict[str, Any]] = []

    with torch.inference_mode():
        for idx, in_path in enumerate(files, start=1):
            out_name = in_path.stem + cli.output_ext
            out_path = output_dir / out_name
            if out_path.exists() and cli.skip_existing and not cli.overwrite:
                skipped += 1
                print(f"[{idx}/{len(files)}] skip existing {out_path.name}", flush=True)
                continue

            try:
                t_file = time.time()
                info = enhance_one_file(
                    degraded_path=str(in_path),
                    output_path=str(out_path),
                    codec=codec,
                    model=model,
                    steps=cli.steps,
                    temperature=cli.temperature,
                    source_sample_rate=source_sample_rate,
                    chunk_seconds=chunk_seconds,
                    overlap_seconds=overlap_seconds,
                    chunk_batch_size=chunk_batch_size,
                    prompt=cli.prompt,
                )
                elapsed = time.time() - t_file
                duration_s = info["output_samples"] / float(info["output_sample_rate"])
                rtf = elapsed / max(duration_s, 1e-8)
                row = {
                    **info,
                    "index": idx,
                    "elapsed_sec": round(elapsed, 3),
                    "audio_duration_sec": round(duration_s, 3),
                    "rtf": round(rtf, 4),
                }
                rows.append(row)
                done += 1
                print(
                    f"[{idx}/{len(files)}] ok {in_path.name} -> {out_path.name} "
                    f"| chunks={info['num_chunks']} batch={info['chunk_batch_size']} "
                    f"overlap={info['overlap_seconds']}s tokens={info['num_tokens']} "
                    f"time={elapsed:.1f}s rtf={rtf:.2f}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001 - keep batch going; record failure
                failed.append({"input_path": str(in_path), "error": repr(exc)})
                print(f"[{idx}/{len(files)}] FAIL {in_path.name}: {exc!r}", flush=True)

    with manifest_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        **meta,
        "processed": done,
        "skipped": skipped,
        "failed": len(failed),
        "failures": failed,
        "manifest": str(manifest_path),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(
        f"done | processed={done} skipped={skipped} failed={len(failed)} "
        f"output_dir={output_dir}",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
