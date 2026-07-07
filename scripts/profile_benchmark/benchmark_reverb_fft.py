#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from statistics import mean, median

import torch
import torch.nn.functional as F


def next_fast_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def conv1d_reverb(clean: torch.Tensor, rir: torch.Tensor) -> torch.Tensor:
    peak = int(rir.abs().argmax().item()) if rir.numel() else 0
    outputs = []
    kernel = rir.flip(0).view(1, 1, -1)
    for channel in clean:
        signal = channel.view(1, 1, -1)
        convolved = F.conv1d(signal, kernel, padding=rir.numel() - 1).flatten()
        convolved = convolved[peak:peak + clean.shape[-1]]
        if convolved.shape[-1] < clean.shape[-1]:
            convolved = F.pad(convolved, (0, clean.shape[-1] - convolved.shape[-1]))
        outputs.append(convolved[: clean.shape[-1]])
    return torch.stack(outputs, dim=0)


def fft_reverb(clean: torch.Tensor, rir: torch.Tensor, use_pow2: bool = True) -> torch.Tensor:
    peak = int(rir.abs().argmax().item()) if rir.numel() else 0
    full_len = clean.shape[-1] + rir.numel() - 1
    fft_len = next_fast_pow2(full_len) if use_pow2 else full_len
    clean_f = torch.fft.rfft(clean, n=fft_len, dim=-1)
    rir_f = torch.fft.rfft(rir.to(clean.device, clean.dtype), n=fft_len, dim=-1)
    convolved = torch.fft.irfft(clean_f * rir_f.unsqueeze(0), n=fft_len, dim=-1)[..., :full_len]
    out = convolved[..., peak:peak + clean.shape[-1]]
    if out.shape[-1] < clean.shape[-1]:
        out = F.pad(out, (0, clean.shape[-1] - out.shape[-1]))
    return out[..., : clean.shape[-1]]


def measure(fn, repeats: int) -> tuple[list[float], torch.Tensor]:
    times = []
    out = None
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    assert out is not None
    return times, out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare current time-domain RIR conv1d with FFT convolution.")
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--rir-seconds", type=float, default=2.0)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-pow2", action="store_true", help="Use exact FFT length instead of next power of 2.")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    signal_len = int(round(args.sample_rate * args.seconds))
    rir_len = int(round(args.sample_rate * args.rir_seconds))
    full_len = signal_len + rir_len - 1
    fft_len = full_len if args.no_pow2 else next_fast_pow2(full_len)

    generator = torch.Generator(device="cpu").manual_seed(1234)
    clean = torch.randn(args.channels, signal_len, generator=generator, dtype=torch.float32).to(device)
    rir = torch.randn(rir_len, generator=generator, dtype=torch.float32).to(device)
    rir = rir / rir.abs().amax().clamp_min(1e-8)

    print("RIR convolution benchmark")
    print(f"  device: {device} | threads: {args.threads}")
    print(f"  clean: channels={args.channels}, samples={signal_len} ({args.seconds:g}s @ {args.sample_rate}Hz)")
    print(f"  rir: samples={rir_len} ({args.rir_seconds:g}s @ {args.sample_rate}Hz)")
    print(f"  full convolution length: {full_len} | fft_len: {fft_len}")

    # Warm FFT plan / kernels.
    fft_reverb(clean, rir, use_pow2=not args.no_pow2)

    conv_times, conv_out = measure(lambda: conv1d_reverb(clean, rir), args.repeats)
    fft_times, fft_out = measure(lambda: fft_reverb(clean, rir, use_pow2=not args.no_pow2), args.repeats)

    diff = (conv_out - fft_out).abs()
    denom = conv_out.abs().amax().clamp_min(1e-8)

    print("\nResults")
    print(
        f"  conv1d: mean={mean(conv_times):.4f}s median={median(conv_times):.4f}s "
        f"min={min(conv_times):.4f}s max={max(conv_times):.4f}s"
    )
    print(
        f"  fft:    mean={mean(fft_times):.4f}s median={median(fft_times):.4f}s "
        f"min={min(fft_times):.4f}s max={max(fft_times):.4f}s"
    )
    if mean(fft_times) > 0:
        print(f"  speedup: {mean(conv_times) / mean(fft_times):.1f}x")
    print(f"  max_abs_diff: {diff.max().item():.6g}")
    print(f"  relative_max_diff: {(diff.max() / denom).item():.6g}")


if __name__ == "__main__":
    main()
