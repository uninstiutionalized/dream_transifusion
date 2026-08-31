#!/usr/bin/env python3
"""Estimate effective bandwidth with URGENT energy-based algorithm."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from functools import partial
from tqdm.contrib.concurrent import process_map


def estimate_bandwidth(audio_path, threshold=-50.0, nfft=512, hop=256, sample_rate=16000):
    audio, fs = sf.read(str(audio_path))
    if audio.ndim > 1:
        audio = audio.T
    else:
        audio = audio[None, :]
    n_fft = int(nfft / sample_rate * fs)
    hop_length = int(hop / sample_rate * fs)
    spec = torch.stft(
        torch.from_numpy(audio),
        n_fft=n_fft,
        hop_length=hop_length,
        window=torch.hann_window(n_fft),
        onesided=True,
        return_complex=True,
    )
    freq = torch.fft.rfftfreq(n_fft, d=1 / fs)
    power = spec.real.pow(2) + spec.imag.pow(2)
    mean_power = power.mean(2)
    peak = mean_power.max(1).values
    min_energy = peak.min() * 10 ** (threshold / 10)
    for i in range(len(freq) - 1, -1, -1):
        if mean_power[:, i].min() > min_energy:
            return float(freq[i].item())
    return 0.0


def summarize(bws):
    bws = np.asarray(bws, dtype=np.float64)
    return {
        "n": int(len(bws)),
        "mean_hz": float(bws.mean()),
        "median_hz": float(np.median(bws)),
        "std_hz": float(bws.std()),
        "min_hz": float(bws.min()),
        "max_hz": float(bws.max()),
        "p25_hz": float(np.percentile(bws, 25)),
        "p75_hz": float(np.percentile(bws, 75)),
        "ge_8k": float((bws >= 8000).mean()),
        "ge_10k": float((bws >= 10000).mean()),
        "ge_12k": float((bws >= 12000).mean()),
        "method": "URGENT energy-based, threshold=-50dB, nfft=512@16k scaled",
    }


def main():
    outdir = Path(
        "/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/outputs_oracle_gt_token/_bandwidth_compare"
    )
    outdir.mkdir(parents=True, exist_ok=True)
    dirs = {
        "scratch_40000": Path(
            "/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/outputs_oracle_gt_token/"
            "SenSE_CFM_Base_clean24k_enhancement_scratch_4000step"
        ),
        "ft_9000step": Path(
            "/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/outputs_oracle_gt_token/"
            "SenSE_CFM_Base_clean24k_enhancement_ft_9000step/urgent2026_simulation_non_blind/0"
        ),
    }

    summary = {}
    for name, d in dirs.items():
        files = sorted(d.rglob("*.wav"))
        print(f"[run] {name}: {len(files)} files", flush=True)
        bws = process_map(estimate_bandwidth, files, max_workers=16, chunksize=8, desc=name)
        out = summarize(bws)
        summary[name] = out
        per = {p.stem: float(bw) for p, bw in zip(files, bws)}
        with open(outdir / f"{name}.json", "w") as f:
            json.dump({"summary": out, "per_file": per}, f)
        print(json.dumps(out, indent=2), flush=True)

    s = json.load(open(outdir / "scratch_40000.json"))
    f = json.load(open(outdir / "ft_9000step.json"))
    common = sorted(set(s["per_file"]) & set(f["per_file"]))
    deltas = np.array([s["per_file"][k] - f["per_file"][k] for k in common])
    paired = {
        "n_common": len(common),
        "mean_delta_hz": float(deltas.mean()),
        "median_delta_hz": float(np.median(deltas)),
        "pct_scratch_higher": float((deltas > 0).mean()),
        "pct_scratch_lower": float((deltas < 0).mean()),
        "pct_equal": float((deltas == 0).mean()),
    }
    summary["paired"] = paired
    with open(outdir / "summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)
    print("=== paired ===", flush=True)
    print(json.dumps(paired, indent=2), flush=True)


if __name__ == "__main__":
    main()
