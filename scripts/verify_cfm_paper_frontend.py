#!/usr/bin/env python3
"""Compare real-component S3 and BigVGAN frontends with CPU references."""

import argparse
import json
from pathlib import Path

import s3tokenizer
import torch

from sense.model.modules import get_bigvgan_mel_spectrogram
from sense.model.paper_frontend import s3_log_mel_real


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
    device = torch.device(args.device)
    if device.type == "npu":
        torch.npu.set_device(device)
    rows = []
    for length in (9600, 32000, 47999):
        torch.manual_seed(length)
        wave = torch.randn(length) * 0.1
        for name, baseline, candidate in (
            ("s3", s3tokenizer.log_mel_spectrogram, s3_log_mel_real),
            ("bigvgan", lambda w: get_bigvgan_mel_spectrogram(w[None]), lambda w: get_bigvgan_mel_spectrogram(w[None])),
        ):
            expected = baseline(wave)
            actual = candidate(wave.to(device)).cpu()
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            rows.append(
                {
                    "frontend": name,
                    "samples": length,
                    "shape": list(actual.shape),
                    "max_abs_difference": float((actual - expected).abs().max()),
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print("FRONTEND_VERIFIED " + json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
