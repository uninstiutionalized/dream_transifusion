#!/usr/bin/env python3
"""CPU/Ascend parity and timing probe for the SMDM-170M checkpoint.

The upstream SMDM code assumes CUDA-only flash-attn, xformers and rotary
extensions.  The vendored implementation keeps the mathematical fallback
path for CPU and NPU, so this probe compares the same weights and token input
on both devices.  Sampling is deliberately greedy and deterministic.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
SMDM = ROOT / "third_party" / "SMDM"
sys.path.insert(0, str(SMDM))
from lit_gpt.config import Config  # noqa: E402
from lit_gpt.diffmodel import TransEncoder  # noqa: E402


def load_model(checkpoint: Path, device: torch.device) -> TransEncoder:
    model = TransEncoder.from_name("Diff_LLaMA_170M").to(device).eval()
    state = load_file(str(checkpoint), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--npu", action="store_true")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    torch.manual_seed(1234)
    ids = torch.randint(0, 32000, (1, args.seq_len), dtype=torch.long)
    devices = [torch.device("cpu")]
    if args.npu:
        import torch_npu  # noqa: F401
        devices.append(torch.device("npu:0"))
    results = {}
    cpu_logits = None
    for device in devices:
        model = load_model(args.checkpoint, device)
        x = ids.to(device)
        for _ in range(args.warmup):
            model(x)
        if device.type == "npu":
            torch.npu.synchronize()
        t0 = time.perf_counter()
        out = None
        for _ in range(args.iters):
            out = model(x)
        if device.type == "npu":
            torch.npu.synchronize()
        elapsed = (time.perf_counter() - t0) / args.iters
        logits = out.float().cpu()
        if device.type == "cpu":
            cpu_logits = logits
        results[str(device)] = {"shape": list(logits.shape), "mean_s": elapsed,
                                "argmax": logits.argmax(-1).tolist()}
        del model
    if "npu:0" in results:
        npu_logits = None
        # recompute only the compact comparison output to avoid retaining NPU tensors
        npu_model = load_model(args.checkpoint, torch.device("npu:0"))
        npu_logits = npu_model(ids.to("npu:0")).float().cpu()
        results["parity"] = {"max_abs": float((cpu_logits - npu_logits).abs().max()),
                              "mean_abs": float((cpu_logits - npu_logits).abs().mean()),
                              "argmax_equal": bool(torch.equal(cpu_logits.argmax(-1), npu_logits.argmax(-1)))}
    text = json.dumps(results, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
