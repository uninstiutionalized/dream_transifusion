#!/usr/bin/env python3
"""Export a Trainer CFM .pt checkpoint to inference-only safetensors."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file


MEL_SPEC_BUFFER_KEYS = (
    "mel_spec.mel_stft.mel_scale.fb",
    "mel_spec.mel_stft.spectrogram.window",
)
SKIP_KEYS = {"initted", "step", "update"}


def export_infer_ckpt(src: Path, dst: Path) -> None:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    if "ema_model_state_dict" not in ckpt:
        raise KeyError(f"{src} has no ema_model_state_dict")

    state = {}
    for key, value in ckpt["ema_model_state_dict"].items():
        if not torch.is_tensor(value):
            continue
        name = key.removeprefix("ema_model.")
        if name in SKIP_KEYS or name in MEL_SPEC_BUFFER_KEYS:
            continue
        state[name] = value.detach().cpu().contiguous()

    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, dst)
    print(f"exported {len(state)} tensors -> {dst} ({dst.stat().st_size / 1e9:.3f} GB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path, help="Source Trainer checkpoint (.pt)")
    parser.add_argument(
        "dst",
        type=Path,
        nargs="?",
        help="Destination infer checkpoint (.safetensors). Default: <stem>_infer.safetensors",
    )
    args = parser.parse_args()

    src = args.src.expanduser().resolve()
    if args.dst is None:
        dst = src.with_name(f"{src.stem}_infer.safetensors")
    else:
        dst = args.dst.expanduser().resolve()

    export_infer_ckpt(src, dst)


if __name__ == "__main__":
    main()
