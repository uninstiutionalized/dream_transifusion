#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# Set these before importing huggingface_hub internals.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from huggingface_hub import snapshot_download

MODELS = [
    {
        "repo_id": "Dream-org/Dream-v0-Instruct-7B",
        "local_dir": Path("/root/autodl-fs/1_CKPT/models/Dream-v0-Instruct-7B"),
        "required": [
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors",
            "model-00004-of-00004.safetensors",
        ],
    },
    {
        "repo_id": "microsoft/wavlm-large",
        "local_dir": Path("/root/autodl-fs/1_CKPT/models/wavlm-large"),
        "required": [
            "config.json",
            "preprocessor_config.json",
            "pytorch_model.bin",
        ],
    },
]


def validate(model: dict[str, object]) -> list[str]:
    local_dir = Path(model["local_dir"])
    missing = []
    for filename in model["required"]:
        path = local_dir / str(filename)
        if not path.is_file() or path.stat().st_size <= 0:
            missing.append(str(filename))
    return missing


def download_one(model: dict[str, object], max_workers: int, retries: int, check_only: bool, endpoint: str | None) -> None:
    repo_id = str(model["repo_id"])
    local_dir = Path(model["local_dir"])
    local_dir.mkdir(parents=True, exist_ok=True)

    missing = validate(model)
    if not missing:
        print(f"[ok] {repo_id} already complete at {local_dir}", flush=True)
        return
    print(f"[need] {repo_id} missing: {', '.join(missing)}", flush=True)
    if check_only:
        raise SystemExit(2)

    last_error = None
    for attempt in range(1, retries + 1):
        try:
            print(f"[download] {repo_id} attempt {attempt}/{retries} -> {local_dir}", flush=True)
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(local_dir),
                max_workers=max_workers,
                endpoint=endpoint,
            )
            missing = validate(model)
            if not missing:
                print(f"[ok] {repo_id} complete", flush=True)
                return
            raise RuntimeError(f"download returned but files are still missing: {', '.join(missing)}")
        except Exception as exc:
            last_error = exc
            print(f"[warn] {repo_id} failed: {exc}", flush=True)
            if attempt < retries:
                sleep_s = min(60, 5 * attempt)
                print(f"[retry] sleeping {sleep_s}s", flush=True)
                time.sleep(sleep_s)
    raise RuntimeError(f"failed to download {repo_id}: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify Dream-GSR stronger model checkpoints.")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--retries", type=int, default=20)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
        help="Hugging Face endpoint. Defaults to hf-mirror.com; use https://huggingface.co for the official endpoint.",
    )
    args = parser.parse_args()

    for model in MODELS:
        download_one(
            model,
            max_workers=args.max_workers,
            retries=args.retries,
            check_only=args.check_only,
            endpoint=args.endpoint,
        )


if __name__ == "__main__":
    main()
