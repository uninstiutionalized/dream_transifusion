#!/usr/bin/env python3
"""Encode a directory of waveforms with frozen S3Tokenizer v1 → per-file ``.npy``.

Layout mirrors Dream token dumps:
  <output-dir>/tokens/{stem}.npy
  <output-dir>/manifest.jsonl
  <output-dir>/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from enhance_dream.s3tokenizer_target import (  # noqa: E402
    DEFAULT_S3_DOWNLOAD_ROOT,
    DEFAULT_S3_MODEL_NAME,
    S3TokenizerTarget,
)
from online_degrade_pairs.audio_file_dataset import (  # noqa: E402
    DEFAULT_AUDIO_EXTS,
    convert_channels,
    load_audio,
    scan_audio_files,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--s3tokenizer-download-root",
        type=Path,
        default=Path(DEFAULT_S3_DOWNLOAD_ROOT),
    )
    p.add_argument("--s3tokenizer-model-name", default=DEFAULT_S3_MODEL_NAME)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    cli = _parse_args()
    input_dir = cli.input_dir.expanduser().resolve()
    output_dir = cli.output_dir.expanduser().resolve()
    tokens_dir = output_dir / "tokens"
    tokens_dir.mkdir(parents=True, exist_ok=True)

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

    device = torch.device(cli.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)

    print(
        f"loading S3Tokenizer model={cli.s3tokenizer_model_name} "
        f"root={cli.s3tokenizer_download_root} device={device} files={len(files)} "
        f"shard={cli.shard_index}/{cli.num_shards}",
        flush=True,
    )
    t0 = time.time()
    tokenizer = S3TokenizerTarget(
        model_name=cli.s3tokenizer_model_name,
        download_root=cli.s3tokenizer_download_root,
        device=device,
        # Accept native file rate via encode_wav(sample_rate=...); default unused.
        sample_rate=16000,
    )
    print(
        f"tokenizer ready in {time.time() - t0:.1f}s codebook={tokenizer.codebook_size} "
        f"token_rate={tokenizer.token_rate} encoder_sr={tokenizer.encoder_sample_rate}",
        flush=True,
    )

    rows: list[dict] = []
    for idx, path in enumerate(files):
        out_npy = tokens_dir / f"{path.stem}.npy"
        if out_npy.is_file() and cli.skip_existing and not cli.overwrite:
            print(f"skip existing {path.stem}", flush=True)
            continue

        t_file = time.time()
        wav, in_sr = load_audio(path)
        wav = convert_channels(wav, 1)
        if wav.dim() == 2:
            wav = wav[0]
        wav = wav.to(dtype=torch.float32)
        codes, lengths = tokenizer.encode_wav_with_lengths(
            wav.unsqueeze(0),
            sample_rate=int(in_sr),
        )
        n = int(lengths[0])
        codes_np = codes[0, :n].detach().cpu().numpy().astype(np.int64)
        np.save(out_npy, codes_np)

        row = {
            "stem": path.stem,
            "input_path": str(path),
            "tokens_path": str(out_npy),
            "input_sr": int(in_sr),
            "input_samples": int(wav.numel()),
            "duration_sec": float(wav.numel()) / float(in_sr),
            "num_tokens": int(n),
            "elapsed_sec": round(time.time() - t_file, 3),
        }
        rows.append(row)
        print(
            f"[{idx + 1}/{len(files)}] {path.stem} tokens={n} "
            f"dur={row['duration_sec']:.2f}s sr={in_sr} elapsed={row['elapsed_sec']:.2f}s",
            flush=True,
        )

    manifest_path = output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "mode": "s3_tokenizer_encode",
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "s3tokenizer_model_name": cli.s3tokenizer_model_name,
        "s3tokenizer_download_root": str(cli.s3tokenizer_download_root),
        "codebook_size": int(tokenizer.codebook_size),
        "token_rate": float(tokenizer.token_rate),
        "encoder_sample_rate": int(tokenizer.encoder_sample_rate),
        "shard_index": int(cli.shard_index),
        "num_shards": int(cli.num_shards),
        "num_files": len(rows),
        "total_tokens": int(sum(r["num_tokens"] for r in rows)),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"done files={len(rows)} output_dir={output_dir}", flush=True)


if __name__ == "__main__":
    main()
