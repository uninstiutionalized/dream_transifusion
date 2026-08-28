#!/usr/bin/env python3
"""Dump Dream-GSR predicted S3 tokens (no SenSE CFM / waveform decode).

Mirrors ``scripts/infer_batch.py`` restore settings (decode strategy / varlen cap / overlap)
but stops after ``restore_codes`` and writes per-utterance ``.npy`` token sequences.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from online_degrade_pairs.audio_file_dataset import (  # noqa: E402
    DEFAULT_AUDIO_EXTS,
    convert_channels,
    load_audio,
    scan_audio_files,
)

from enhance_dream.audio_backend import (  # noqa: E402
    assert_compatible_audio_backend,
    audio_backend_identity,
    build_audio_backend,
)
from enhance_dream.inference import (  # noqa: E402
    DECODE_STRATEGIES,
    DEFAULT_WINNER_SEGMENTS,
    _chunk_starts,
    _resample_mono_batch,
    _resample_waveform,
    _scale_sample_lengths,
    _to_mono_1d,
    _varlen_chunk_starts,
    normalize_decode_strategy,
    restore_codes,
    uses_native_varlen_restore,
)
from scripts.infer_batch import (  # noqa: E402
    _LEGACY_RUN_CONFIG_DEFAULTS,
    _PATH_KEYS,
    _namespace_from_run_config,
    _resolve_repo_path,
)
from train import (  # noqa: E402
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
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--decode-strategy", default="winner", choices=DECODE_STRATEGIES)
    p.add_argument("--winner-segments", type=int, default=DEFAULT_WINNER_SEGMENTS)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument(
        "--chunk-seconds",
        type=float,
        default=None,
        help="Varlen train-max / chunk cap in seconds. Defaults to run config ``seconds``.",
    )
    p.add_argument("--overlap-seconds", type=float, default=1.0)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def _prepare_model_tokens_only(args_ns: argparse.Namespace, checkpoint_path: Path, device: torch.device):
    for key, default in _LEGACY_RUN_CONFIG_DEFAULTS.items():
        if not hasattr(args_ns, key):
            setattr(args_ns, key, default)

    for key in _PATH_KEYS:
        value = getattr(args_ns, key, None)
        if value:
            setattr(args_ns, key, _resolve_repo_path(value))

    args_ns.device = str(device)
    # Tokens only: skip SenSE CFM / BigVGAN load.
    args_ns.sense_load_decoder = False
    if getattr(args_ns, "audio_token_rate", None) is None:
        args_ns.audio_token_rate = 50.0

    audio_backend = build_audio_backend(args_ns)
    identity = audio_backend_identity(args_ns, backend=audio_backend)
    for key, value in identity.items():
        setattr(args_ns, key, value)

    model = build_enhancer(args_ns).to(device)
    freeze_for_train_mode(model, args_ns.train_mode, args_ns)
    if getattr(args_ns, "trainable_param_dtype", "float32") == "float32":
        cast_trainable_parameters(model, torch.float32)

    checkpoint, resolved_ckpt = load_resume_checkpoint(checkpoint_path)
    ckpt_identity = checkpoint.get("audio_backend") or checkpoint.get("args") or vars(args_ns)
    assert_compatible_audio_backend(
        ckpt_identity,
        args_ns,
        context=f"token dump from {resolved_ckpt}",
    )
    load_trainable_state(model, checkpoint["model_trainable"])
    model.eval()
    return audio_backend, model, resolved_ckpt, int(checkpoint.get("step", -1))


def _token_count_for_samples(num_samples: int, sample_rate: int, token_rate: float) -> int:
    return max(1, int(round(float(num_samples) / float(sample_rate) * float(token_rate))))


@torch.no_grad()
def _restore_codes_batch(
    wav_batch: torch.Tensor,
    *,
    model,
    tokenizer,
    source_sample_rate: int,
    steps: int,
    temperature: float,
    prompt: str,
    decode_strategy: str,
    winner_segments: int,
    valid_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Dream-only restore; returns ``(pred_codes [B, L], code_lengths [B] | None)``."""
    wav_batch = wav_batch.to(device=model.device, dtype=torch.float32)
    backend_sr = int(tokenizer.sample_rate)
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
    return pred_codes, code_lengths


@torch.no_grad()
def dump_one_file(
    path: Path,
    *,
    model,
    backend,
    source_sample_rate: int,
    chunk_seconds: float,
    overlap_seconds: float,
    steps: int,
    temperature: float,
    prompt: str,
    decode_strategy: str,
    winner_segments: int,
    variable_length: bool,
) -> dict[str, Any]:
    tokenizer = backend.tokenizer
    token_rate = float(backend.token_rate)
    backend_sr = int(tokenizer.sample_rate)

    wav_native, in_sr = load_audio(path)
    wav_native = convert_channels(wav_native, 1)
    wav_source = _to_mono_1d(_resample_waveform(wav_native, in_sr, source_sample_rate)).cpu().float()
    total = int(wav_source.numel())

    if source_sample_rate != backend_sr:
        raise ValueError(
            "Token dump requires source_sample_rate == tokenizer sample_rate "
            f"(got source={source_sample_rate}, tokenizer={backend_sr})"
        )

    native_varlen = uses_native_varlen_restore(
        total,
        sample_rate=source_sample_rate,
        max_seconds=chunk_seconds,
        variable_length=variable_length,
    )

    if native_varlen:
        pred_codes, code_lengths = _restore_codes_batch(
            wav_source.unsqueeze(0),
            model=model,
            tokenizer=tokenizer,
            source_sample_rate=source_sample_rate,
            steps=steps,
            temperature=temperature,
            prompt=prompt,
            decode_strategy=decode_strategy,
            winner_segments=winner_segments,
            valid_lengths=torch.tensor([total], dtype=torch.long),
        )
        n = int(code_lengths[0]) if code_lengths is not None else int(pred_codes.shape[1])
        codes = pred_codes[0, :n].detach().cpu().tolist()
        restore_mode = "variable_length"
        num_chunks = 1
        starts: list[int] = [0]
    else:
        chunk_samples = int(round(source_sample_rate * float(chunk_seconds)))
        overlap_samples = int(round(source_sample_rate * float(overlap_seconds)))
        hop_samples = chunk_samples - overlap_samples
        if chunk_samples <= 0 or hop_samples <= 0:
            raise ValueError(f"Invalid chunk/hop: chunk={chunk_samples} hop={hop_samples}")
        starts = (
            _varlen_chunk_starts(total, chunk_samples, hop_samples)
            if variable_length
            else _chunk_starts(total, chunk_samples, hop_samples)
        )

        hop_tokens = _token_count_for_samples(hop_samples, source_sample_rate, token_rate)
        stitched: list[int] = []
        for start in starts:
            end = min(start + chunk_samples, total)
            valid = end - start
            chunk = wav_source[start:end]
            if valid < chunk_samples:
                chunk = F.pad(chunk, (0, chunk_samples - valid))
            pred_codes, code_lengths = _restore_codes_batch(
                chunk.unsqueeze(0),
                model=model,
                tokenizer=tokenizer,
                source_sample_rate=source_sample_rate,
                steps=steps,
                temperature=temperature,
                prompt=prompt,
                decode_strategy=decode_strategy,
                winner_segments=winner_segments,
                valid_lengths=torch.tensor([valid], dtype=torch.long) if variable_length else None,
            )
            n = int(code_lengths[0]) if code_lengths is not None else int(pred_codes.shape[1])
            valid_codes = pred_codes[0, :n].detach().cpu().tolist()
            if not stitched:
                stitched = list(valid_codes)
            else:
                stitched.extend(valid_codes[hop_tokens:] if hop_tokens < len(valid_codes) else [])

        target_tokens = _token_count_for_samples(total, source_sample_rate, token_rate)
        codes = stitched[:target_tokens]
        restore_mode = "variable_length_chunked" if variable_length else "fixed_length"
        num_chunks = len(starts)

    return {
        "input_path": str(path),
        "input_sr": int(in_sr),
        "source_sample_rate": int(source_sample_rate),
        "duration_sec": total / float(source_sample_rate),
        "input_samples": total,
        "pred_codes": codes,
        "pred_num_tokens": len(codes),
        "num_chunks": num_chunks,
        "chunk_starts": starts,
        "restore_mode": restore_mode,
        "token_rate": token_rate,
    }


def main() -> None:
    cli = _parse_args()
    run_dir = cli.run_dir.expanduser().resolve()
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing run config: {config_path}")

    checkpoint_path = (cli.checkpoint or (run_dir / "latest.pt")).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    input_dir = cli.input_dir.expanduser().resolve()
    output_dir = cli.output_dir.expanduser().resolve()
    tokens_dir = output_dir / "tokens"
    tokens_dir.mkdir(parents=True, exist_ok=True)

    args_ns = _namespace_from_run_config(config_path)
    _ = torch_dtype(args_ns.dtype)

    device = torch.device(cli.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)

    seed = cli.seed if cli.seed is not None else int(getattr(args_ns, "seed", 42))
    set_seed(seed)

    files = sorted(scan_audio_files(input_dir, exts=DEFAULT_AUDIO_EXTS))
    if cli.num_shards < 1:
        raise ValueError(f"--num-shards must be >= 1, got {cli.num_shards}")
    if not (0 <= int(cli.shard_index) < int(cli.num_shards)):
        raise ValueError(f"--shard-index must be in [0, {cli.num_shards}), got {cli.shard_index}")
    if int(cli.num_shards) > 1:
        files = [p for i, p in enumerate(files) if i % int(cli.num_shards) == int(cli.shard_index)]
    if cli.limit and cli.limit > 0:
        files = files[: cli.limit]
    if not files:
        raise FileNotFoundError(f"No audio files under {input_dir}")

    print(
        f"loading tokens-only model run={run_dir} ckpt={checkpoint_path} "
        f"device={device} files={len(files)} shard={cli.shard_index}/{cli.num_shards}",
        flush=True,
    )
    t0 = time.time()
    backend, model, resolved_ckpt, ckpt_step = _prepare_model_tokens_only(args_ns, checkpoint_path, device)
    source_sample_rate = int(args_ns.sample_rate)
    variable_length = bool(getattr(args_ns, "variable_length", False))
    chunk_seconds = float(cli.chunk_seconds if cli.chunk_seconds is not None else getattr(args_ns, "seconds", 10.0))
    overlap_seconds = float(cli.overlap_seconds)
    decode_strategy = normalize_decode_strategy(cli.decode_strategy)
    print(
        f"model ready in {time.time() - t0:.1f}s step={ckpt_step} backend={backend.name} "
        f"sr={source_sample_rate} token_rate={backend.token_rate} sense_load_decoder=False "
        f"decode={decode_strategy} steps={cli.steps} cap={chunk_seconds}s "
        f"overlap={overlap_seconds}s varlen={variable_length}",
        flush=True,
    )

    manifest_path = output_dir / "manifest.jsonl"
    rows: list[dict[str, Any]] = []
    for idx, path in enumerate(files):
        out_npy = tokens_dir / f"{path.stem}.npy"
        if out_npy.is_file() and cli.skip_existing and not cli.overwrite:
            print(f"skip existing {path.stem}", flush=True)
            continue
        t_file = time.time()
        rec = dump_one_file(
            path,
            model=model,
            backend=backend,
            source_sample_rate=source_sample_rate,
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
            steps=int(cli.steps),
            temperature=float(cli.temperature),
            prompt=cli.prompt,
            decode_strategy=decode_strategy,
            winner_segments=int(cli.winner_segments),
            variable_length=variable_length,
        )
        np.save(out_npy, np.asarray(rec["pred_codes"], dtype=np.int64))
        row = {
            "stem": path.stem,
            "input_path": str(path),
            "tokens_path": str(out_npy),
            "pred_num_tokens": rec["pred_num_tokens"],
            "duration_sec": rec["duration_sec"],
            "num_chunks": rec["num_chunks"],
            "restore_mode": rec["restore_mode"],
            "elapsed_sec": round(time.time() - t_file, 3),
        }
        rows.append(row)
        print(
            f"[{idx + 1}/{len(files)}] {path.stem} tokens={rec['pred_num_tokens']} "
            f"chunks={rec['num_chunks']} mode={rec['restore_mode']} "
            f"dur={rec['duration_sec']:.2f}s elapsed={row['elapsed_sec']:.1f}s",
            flush=True,
        )

    with manifest_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(resolved_ckpt),
        "checkpoint_step": ckpt_step,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "sense_load_decoder": False,
        "decode_strategy": decode_strategy,
        "steps": int(cli.steps),
        "temperature": float(cli.temperature),
        "chunk_seconds": chunk_seconds,
        "overlap_seconds": overlap_seconds,
        "variable_length": variable_length,
        "sample_rate": source_sample_rate,
        "token_rate": float(backend.token_rate),
        "shard_index": int(cli.shard_index),
        "num_shards": int(cli.num_shards),
        "num_files": len(rows),
        "total_tokens": int(sum(r["pred_num_tokens"] for r in rows)),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"done files={len(rows)} output_dir={output_dir}", flush=True)


if __name__ == "__main__":
    main()
