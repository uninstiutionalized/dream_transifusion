#!/usr/bin/env python3
"""Run the official GAP-URGENet long-form inference on URGENT audio.

The upstream long-form entry point keeps the official eight-second window and
four-second overlap.  This wrapper only supplies the fixed local checkpoint
paths and iterates over ``fileid_*.flac``; model preprocessing and overlap
handling remain in the upstream implementation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dewavlm", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--vocoder", type=Path, required=True)
    p.add_argument("--predictor", type=Path, required=True)
    p.add_argument("--postnet", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--enable-plc", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    repo = Path(__file__).resolve().parent / "sources" / "gap-urgenet"
    sys.path.insert(0, str(repo))
    import soundfile as sf
    import torch
    from models.gap_urgenet import GAP_URGENet
    from inference.inference_long import inference_file

    files = sorted(args.input_dir.glob("fileid_*.flac"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"No fileid_*.flac files in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = GAP_URGENet(
        dewavlm_ckpt_path=str(args.dewavlm),
        adapter_ckpt_path=str(args.adapter),
        vocoder_ckpt_path=str(args.vocoder),
        predictor_ckpt_path=str(args.predictor),
        postnet_ckpt_path=str(args.postnet),
    ).to(torch.device(args.device)).eval()

    for i, src in enumerate(files, 1):
        dst = args.output_dir / f"{src.stem}.wav"
        inference_file(str(src), str(dst), model, enable_plc=args.enable_plc)
        # Validate the output immediately so a partial run is easy to audit.
        _, sr = sf.read(dst, dtype="float32")
        print(f"[{i}/{len(files)}] {src.name} -> {dst} ({sr} Hz)", flush=True)


if __name__ == "__main__":
    main()
