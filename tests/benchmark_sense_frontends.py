"""Steady-state CPU-DSP versus NPU-DSP benchmark for SenSE frontend."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from scripts.train_sense_cfm_ascend import CPUFrontendBatchProcessor, NPUFrontendBatchProcessor


def _sync() -> None:
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


def _measure(fn, repeats: int) -> list[float]:
    values = []
    for _ in range(repeats):
        _sync()
        start = time.perf_counter()
        fn()
        _sync()
        values.append(time.perf_counter() - start)
    return values


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--s3-root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not torch.npu.is_available():
        raise RuntimeError("Ascend NPU is required")

    sample_rate = 24000
    width = int(round(args.seconds * sample_rate))
    torch.manual_seed(179)
    clean = torch.randn(args.batch_size, width, dtype=torch.float32) * 0.03
    degraded = clean + torch.randn_like(clean) * 0.01
    batch = {
        "clean": clean,
        "degraded": degraded,
        "valid_lengths": torch.full((args.batch_size,), width, dtype=torch.long),
    }
    mel_kwargs = {
        "n_fft": 1024,
        "hop_length": 256,
        "win_length": 1024,
        "n_mel_channels": 100,
        "target_sample_rate": 24000,
        "mel_spec_type": "bigvgan",
    }
    cpu = CPUFrontendBatchProcessor(
        "speech_tokenizer_v1", args.s3_root, mel_kwargs, torch.device("npu")
    )
    npu = NPUFrontendBatchProcessor("speech_tokenizer_v1", args.s3_root, torch.device("npu"))
    # The quantizer is the same NPU model in both cases; only waveform DSP and
    # host/device transfers differ.
    npu.s3 = cpu.s3

    def cpu_call():
        return cpu(batch, None, torch.device("npu"))

    def npu_call():
        return npu(batch, None, torch.device("npu"))

    # Run both warmups before collecting timings so first-use CANN compilation
    # is reported separately from steady state.
    cpu_warmup = _measure(cpu_call, args.warmup)
    npu_warmup = _measure(npu_call, args.warmup)
    cpu_seconds = _measure(cpu_call, args.repeats)
    npu_seconds = _measure(npu_call, args.repeats)
    report = {
        "batch_size": args.batch_size,
        "seconds": args.seconds,
        "sample_rate": sample_rate,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cpu_frontend_seconds": cpu_seconds,
        "npu_frontend_seconds": npu_seconds,
        "cpu_median_seconds": sorted(cpu_seconds)[len(cpu_seconds) // 2],
        "npu_median_seconds": sorted(npu_seconds)[len(npu_seconds) // 2],
        "speedup_cpu_over_npu": sorted(cpu_seconds)[len(cpu_seconds) // 2]
        / sorted(npu_seconds)[len(npu_seconds) // 2],
        "cpu_warmup_seconds": cpu_warmup,
        "npu_warmup_seconds": npu_warmup,
        "cpu_last_parts": {
            "s3": cpu.last_s3_s,
            "mel": cpu.last_mel_s,
            "transfer": cpu.last_transfer_s,
        },
        "npu_last_parts": {"s3": npu.last_s3_s, "mel": npu.last_mel_s, "transfer": npu.last_transfer_s},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
