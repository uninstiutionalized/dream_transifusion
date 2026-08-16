#!/usr/bin/env python3
"""Batch speech restoration inference for Dream-GSR checkpoints.

Loads a training run's config + trainable checkpoint the same way ``train.py``
does (build enhancer → apply LoRA/train mode → load ``model_trainable``), then
runs iterative masked-token restoration over a directory of noisy files.

Supports ``audio_backend`` from the run config:
- ``wavtokenizer`` (default): WavTokenizer decode
- ``s3_sense``: S3 target length + frozen SenSE CFM / BigVGAN (needs a condition wav)

The SenSE CFM condition defaults to the same noisy file the dLLM sees. For an
oracle-clean upper-bound ablation, pass ``--cfm-condition-dir`` with paired
clean files matched by stem. Dream still encodes noisy audio.

Example (single big GPU, e.g. A800 80GB):
  python scripts/infer_batch.py \\
    --run-dir runs/train_en+mls_lora_24k \\
    --input-dir /path/to/blind_noisy \\
    --output-dir outputs/urgent2026_track1_blind_noisy \\
    --limit 2 --device cuda:0

Example (try main-branch winner decode strategy):
  python scripts/infer_batch.py \\
    --run-dir runs/train_en+mls_lora_24k \\
    --input-dir /path/to/blind_noisy \\
    --output-dir outputs/blind_noisy_winner \\
    --decode-strategy winner --limit 2 --device cuda:0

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

import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from online_degrade_pairs.audio_file_dataset import (
    DEFAULT_AUDIO_EXTS,
    convert_channels,
    load_audio,
    scan_audio_files,
)

from enhance_dream.audio_backend import (
    assert_compatible_audio_backend,
    audio_backend_identity,
    build_audio_backend,
)
from enhance_dream.inference import (
    DECODE_STRATEGIES,
    DEFAULT_WINNER_SEGMENTS,
    enhance_one_file,
    normalize_decode_strategy,
    restore_waveforms_varlen,
    _resample_waveform,
    _to_mono_1d,
)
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
_PATH_KEYS = (
    "wavtokenizer_config",
    "wavtokenizer_ckpt",
    "dream_path",
    "wavlm_path",
    "s3tokenizer_download_root",
    "sense_root",
    "sense_fm_config",
    "sense_fm_ckpt",
    "sense_vocoder_path",
)


def index_audio_by_stem(directory: Path) -> dict[str, Path]:
    """Map filename stems to audio paths. Duplicate stems are an error."""
    files = scan_audio_files(directory, exts=DEFAULT_AUDIO_EXTS)
    index: dict[str, Path] = {}
    collisions: list[str] = []
    for path in files:
        stem = path.stem
        if stem in index:
            collisions.append(stem)
        else:
            index[stem] = path
    if collisions:
        dup = ", ".join(sorted(set(collisions))[:10])
        raise ValueError(f"Duplicate stems in {directory}: {dup}")
    return index


def lookup_stem_audio(index: dict[str, Path], noisy_path: Path) -> Path:
    found = index.get(noisy_path.stem)
    if found is None:
        raise FileNotFoundError(
            f"No CFM condition file matching stem {noisy_path.stem!r} (noisy={noisy_path})"
        )
    return found


def _load_mono_at_rate(path: str | Path, sample_rate: int) -> torch.Tensor:
    wav, in_sr = load_audio(path)
    wav = convert_channels(wav, 1)
    wav = _resample_waveform(wav, in_sr, sample_rate)
    return _to_mono_1d(wav).cpu()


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
    parser.add_argument(
        "--cfm-condition-dir",
        type=Path,
        default=None,
        help=(
            "Optional paired CFM condition directory (s3_sense only). Matched to "
            "--input-dir by filename stem. Dream still sees noisy audio; SenSE CFM "
            "uses these waveforms instead (e.g. oracle-clean upper bound). "
            "Default: the same noisy wav as condition."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for restored WAV files + manifest.")
    parser.add_argument("--steps", type=int, default=32, help="Number of iterative remasking steps.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature. <=0 uses greedy argmax (recommended for eval).",
    )
    parser.add_argument(
        "--decode-strategy",
        default="legacy",
        choices=DECODE_STRATEGIES,
        help=(
            "Masked-token commit policy. 'legacy' = linear schedule + max-prob "
            "(default). 'winner' = main-branch late_slow + entropy + seg25."
        ),
    )
    parser.add_argument(
        "--winner-segments",
        type=int,
        default=DEFAULT_WINNER_SEGMENTS,
        help="Segment count for winner seg25 spatial spreading (ignored for legacy).",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Text restoration instruction.")
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=None,
        help="Fixed restore chunk length in seconds (fixed-length training only). Defaults to run config ``seconds``. Ignored when the run was trained with variable_length.",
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
        default=None,
        help=(
            "Restore this many equal-length chunks together (fixed-length runs). "
            "Defaults to 4 for wavtokenizer, 1 for s3_sense. OOM falls back by splitting."
        ),
    )
    parser.add_argument(
        "--file-batch-size",
        type=int,
        default=None,
        help=(
            "Pack this many files into one varlen forward (padding mask). "
            "Ignored for fixed-length runs. Defaults to 4 for variable-length "
            "s3_sense, else 1. OOM splits the batch."
        ),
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
        "--sense-nfe-step",
        type=int,
        default=None,
        help="Override SenSE CFM NFE steps (s3_sense only). Defaults to run config / 8.",
    )
    parser.add_argument(
        "--sense-cfg-strength",
        type=float,
        default=None,
        help="Override SenSE CFG strength (s3_sense only).",
    )
    parser.add_argument(
        "--sense-seed",
        type=int,
        default=None,
        help="Override SenSE CFM sampling seed (s3_sense only).",
    )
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
        help="Output audio container. Sample rate follows the audio backend (24 kHz).",
    )
    return parser.parse_args()


def _namespace_from_run_config(config_path: Path) -> argparse.Namespace:
    with config_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = json.load(f)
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
    *,
    sense_nfe_step: int | None = None,
    sense_cfg_strength: float | None = None,
    sense_seed: int | None = None,
):
    for key in _PATH_KEYS:
        value = getattr(args_ns, key, None)
        if value:
            setattr(args_ns, key, _resolve_repo_path(value))

    backend_name = str(getattr(args_ns, "audio_backend", "wavtokenizer") or "wavtokenizer").strip().lower()
    args_ns.device = str(device)
    # Inference needs waveform decode; always load CFM/BigVGAN for s3_sense.
    if backend_name == "s3_sense":
        args_ns.sense_load_decoder = True
        if sense_nfe_step is not None:
            args_ns.sense_nfe_step = int(sense_nfe_step)
        if sense_cfg_strength is not None:
            args_ns.sense_cfg_strength = float(sense_cfg_strength)
        if sense_seed is not None:
            args_ns.sense_seed = int(sense_seed)
        if getattr(args_ns, "audio_token_rate", None) is None:
            args_ns.audio_token_rate = 50.0
    elif getattr(args_ns, "audio_token_rate", None) is None:
        args_ns.audio_token_rate = 75.0

    audio_backend = build_audio_backend(args_ns)
    identity = audio_backend_identity(args_ns, backend=audio_backend)
    for key, value in identity.items():
        setattr(args_ns, key, value)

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
    ckpt_identity = checkpoint.get("audio_backend") or checkpoint.get("args") or vars(args_ns)
    assert_compatible_audio_backend(
        ckpt_identity,
        args_ns,
        context=f"infer from {resolved_ckpt}",
    )
    load_trainable_state(model, checkpoint["model_trainable"])
    model.eval()

    step = int(checkpoint.get("step", -1))
    return audio_backend, model, resolved_ckpt, step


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

    backend_name = str(getattr(args_ns, "audio_backend", "wavtokenizer") or "wavtokenizer").strip().lower()
    print(
        f"loading model from run={run_dir} checkpoint={checkpoint_path} "
        f"device={device} backend={backend_name} files={len(files)}",
        flush=True,
    )
    t0 = time.time()
    audio_backend, model, resolved_ckpt, ckpt_step = _prepare_model(
        args_ns,
        checkpoint_path,
        device,
        device_map=cli.device_map,
        sense_nfe_step=cli.sense_nfe_step,
        sense_cfg_strength=cli.sense_cfg_strength,
        sense_seed=cli.sense_seed,
    )
    source_sample_rate = int(args_ns.sample_rate)
    variable_length = bool(getattr(args_ns, "variable_length", False))
    chunk_seconds = float(cli.chunk_seconds if cli.chunk_seconds is not None else getattr(args_ns, "seconds", 3.0))
    overlap_seconds = float(cli.overlap_seconds)
    decode_strategy = normalize_decode_strategy(cli.decode_strategy)
    winner_segments = int(cli.winner_segments)
    if cli.chunk_batch_size is not None:
        chunk_batch_size = int(cli.chunk_batch_size)
    else:
        chunk_batch_size = 1 if backend_name == "s3_sense" else 4
    if cli.file_batch_size is not None:
        file_batch_size = max(1, int(cli.file_batch_size))
    elif variable_length:
        file_batch_size = 4 if backend_name == "s3_sense" else 4
    else:
        file_batch_size = 1
    restore_mode = "variable_length" if variable_length else "fixed_length"
    print(
        f"model ready in {time.time() - t0:.1f}s | resolved_ckpt={resolved_ckpt} step={ckpt_step} "
        f"arch={args_ns.model_arch} backend={audio_backend.name} "
        f"sample_rate={source_sample_rate} token_rate={audio_backend.token_rate} "
        f"restore_mode={restore_mode} "
        f"chunk_seconds={chunk_seconds if not variable_length else 'native'} "
        f"overlap_seconds={overlap_seconds if not variable_length else 0} "
        f"chunk_batch_size={chunk_batch_size} file_batch_size={file_batch_size} "
        f"decode_strategy={decode_strategy}",
        flush=True,
    )

    cfm_index: dict[str, Path] | None = None
    cfm_condition_dir: Path | None = None
    if cli.cfm_condition_dir is not None:
        cfm_condition_dir = cli.cfm_condition_dir.expanduser().resolve()
        if not cfm_condition_dir.is_dir():
            raise FileNotFoundError(f"--cfm-condition-dir is not a directory: {cfm_condition_dir}")
        if audio_backend.name != "s3_sense":
            print(
                f"warning: --cfm-condition-dir ignored for backend={audio_backend.name}",
                flush=True,
            )
            cfm_condition_dir = None
        else:
            cfm_index = index_audio_by_stem(cfm_condition_dir)
            print(
                f"cfm_condition_dir={cfm_condition_dir} paired_files={len(cfm_index)}",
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
        "cfm_condition_dir": None if cfm_condition_dir is None else str(cfm_condition_dir),
        "output_dir": str(output_dir),
        "steps": cli.steps,
        "temperature": cli.temperature,
        "decode_strategy": decode_strategy,
        "winner_segments": winner_segments if decode_strategy == "winner" else None,
        "prompt": cli.prompt,
        "chunk_seconds": None if variable_length else chunk_seconds,
        "overlap_seconds": 0.0 if variable_length else overlap_seconds,
        "chunk_batch_size": chunk_batch_size,
        "file_batch_size": file_batch_size,
        "restore_mode": restore_mode,
        "variable_length": variable_length,
        "source_sample_rate": source_sample_rate,
        "codec_sample_rate": int(getattr(args_ns, "codec_sample_rate", source_sample_rate)),
        "audio_backend": audio_backend.name,
        "token_rate": float(audio_backend.token_rate),
        "codebook_size": int(audio_backend.codebook_size),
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

    def _record_ok(idx: int, in_path: Path, out_path: Path, info: dict[str, Any], elapsed: float) -> None:
        nonlocal done
        duration_s = info["output_samples"] / float(info["output_sample_rate"])
        rtf = elapsed / max(duration_s, 1e-8)
        rows.append(
            {
                **info,
                "index": idx,
                "elapsed_sec": round(elapsed, 3),
                "audio_duration_sec": round(duration_s, 3),
                "rtf": round(rtf, 4),
            }
        )
        done += 1
        print(
            f"[{idx}/{len(files)}] ok {in_path.name} -> {out_path.name} "
            f"| backend={info.get('audio_backend')} mode={info.get('restore_mode')} "
            f"chunks={info['num_chunks']} batch={info['chunk_batch_size']} "
            f"tokens={info['num_tokens']} time={elapsed:.1f}s rtf={rtf:.2f}",
            flush=True,
        )

    def _flush_varlen_batch(batch_items: list[dict[str, Any]]) -> None:
        if not batch_items:
            return
        t_batch = time.time()
        wavs = [_load_mono_at_rate(item["in_path"], source_sample_rate) for item in batch_items]
        cfm_wavs = None
        if any(item["cfm_path"] is not None for item in batch_items):
            cfm_wavs = [
                _load_mono_at_rate(item["cfm_path"], source_sample_rate) for item in batch_items
            ]
        parts, batch_info = restore_waveforms_varlen(
            wavs,
            audio_backend=audio_backend,
            model=model,
            source_sample_rate=source_sample_rate,
            cfm_wavs=cfm_wavs,
            steps=cli.steps,
            temperature=cli.temperature,
            prompt=cli.prompt,
            decode_strategy=decode_strategy,
            winner_segments=winner_segments,
        )
        out_sr = int(audio_backend.tokenizer.sample_rate)
        elapsed_each = (time.time() - t_batch) / max(len(batch_items), 1)
        for item, wav_in, wav_out in zip(batch_items, wavs, parts):
            wav_np = wav_out.numpy()
            sf.write(str(item["out_path"]), wav_np, out_sr, subtype="PCM_16")
            info = {
                "input_path": str(item["in_path"]),
                "output_path": str(item["out_path"]),
                "num_tokens": batch_info["num_tokens"],
                "num_chunks": 1,
                "chunk_seconds": None,
                "overlap_seconds": 0.0,
                "hop_seconds": None,
                "chunk_batch_size": batch_info["file_batch_size"],
                "input_samples": int(wav_in.numel()),
                "output_samples": int(wav_np.shape[-1]),
                "output_sample_rate": out_sr,
                "audio_backend": audio_backend.name,
                "token_rate": float(audio_backend.token_rate),
                "steps": int(cli.steps),
                "temperature": float(cli.temperature),
                "prompt": cli.prompt,
                "decode_strategy": decode_strategy,
                "winner_segments": winner_segments if decode_strategy == "winner" else None,
                "cfm_condition_path": item["cfm_path"],
                "cfm_condition_override": bool(item["cfm_path"]),
                "restore_mode": "variable_length",
            }
            _record_ok(item["idx"], item["in_path"], item["out_path"], info, elapsed_each)

    with torch.inference_mode():
        pending: list[dict[str, Any]] = []
        for idx, in_path in enumerate(files, start=1):
            out_name = in_path.stem + cli.output_ext
            out_path = output_dir / out_name
            if out_path.exists() and cli.skip_existing and not cli.overwrite:
                skipped += 1
                print(f"[{idx}/{len(files)}] skip existing {out_path.name}", flush=True)
                continue

            cfm_path = None if cfm_index is None else str(lookup_stem_audio(cfm_index, in_path))
            if variable_length:
                pending.append(
                    {
                        "idx": idx,
                        "in_path": in_path,
                        "out_path": out_path,
                        "cfm_path": cfm_path,
                    }
                )
                if len(pending) >= file_batch_size:
                    try:
                        _flush_varlen_batch(pending)
                    except Exception as exc:  # noqa: BLE001
                        if len(pending) == 1:
                            failed.append({"input_path": str(pending[0]["in_path"]), "error": repr(exc)})
                            print(f"[{pending[0]['idx']}/{len(files)}] FAIL {pending[0]['in_path'].name}: {exc!r}", flush=True)
                        else:
                            print(f"batch FAIL ({len(pending)} files): {exc!r}; retrying one-by-one", flush=True)
                            for item in pending:
                                try:
                                    _flush_varlen_batch([item])
                                except Exception as inner:  # noqa: BLE001
                                    failed.append({"input_path": str(item["in_path"]), "error": repr(inner)})
                                    print(f"[{item['idx']}/{len(files)}] FAIL {item['in_path'].name}: {inner!r}", flush=True)
                    pending = []
                continue

            try:
                t_file = time.time()
                info = enhance_one_file(
                    degraded_path=str(in_path),
                    output_path=str(out_path),
                    audio_backend=audio_backend,
                    model=model,
                    steps=cli.steps,
                    temperature=cli.temperature,
                    source_sample_rate=source_sample_rate,
                    chunk_seconds=chunk_seconds,
                    overlap_seconds=overlap_seconds,
                    chunk_batch_size=chunk_batch_size,
                    prompt=cli.prompt,
                    decode_strategy=decode_strategy,
                    winner_segments=winner_segments,
                    cfm_condition_path=cfm_path,
                    variable_length=False,
                )
                _record_ok(idx, in_path, out_path, info, time.time() - t_file)
            except Exception as exc:  # noqa: BLE001 - keep batch going; record failure
                failed.append({"input_path": str(in_path), "error": repr(exc)})
                print(f"[{idx}/{len(files)}] FAIL {in_path.name}: {exc!r}", flush=True)

        if pending:
            try:
                _flush_varlen_batch(pending)
            except Exception as exc:  # noqa: BLE001
                print(f"batch FAIL ({len(pending)} files): {exc!r}; retrying one-by-one", flush=True)
                for item in pending:
                    try:
                        _flush_varlen_batch([item])
                    except Exception as inner:  # noqa: BLE001
                        failed.append({"input_path": str(item["in_path"]), "error": repr(inner)})
                        print(f"[{item['idx']}/{len(files)}] FAIL {item['in_path'].name}: {inner!r}", flush=True)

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
