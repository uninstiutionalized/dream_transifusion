#!/usr/bin/env python3
"""Compare bandwidth uplift on low-bandwidth noisy inputs after enhancement."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm.contrib.concurrent import process_map


def estimate_bandwidth(audio_path, threshold=-50.0, nfft=512, hop=256, sample_rate=16000):
    audio, fs = sf.read(str(audio_path))
    if audio.ndim > 1:
        audio = audio.T
    else:
        audio = audio[None, :]
    n_fft = int(nfft / sample_rate * fs)
    hop_length = int(hop / sample_rate * fs)
    if n_fft < 16:
        return 0.0
    spec = torch.stft(
        torch.from_numpy(np.asarray(audio, dtype=np.float64)),
        n_fft=n_fft,
        hop_length=max(hop_length, 1),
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


def bw_map(dirpath, label):
    files = sorted(Path(dirpath).rglob("*.wav")) + sorted(Path(dirpath).rglob("*.flac"))
    print(f"[run] {label}: {len(files)} files", flush=True)
    bws = process_map(estimate_bandwidth, files, max_workers=16, chunksize=8, desc=label)
    return {p.stem: float(bw) for p, bw in zip(files, bws)}


def summarize(name, arr):
    arr = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_hz": float(arr.mean()) if len(arr) else None,
        "median_hz": float(np.median(arr)) if len(arr) else None,
        "mean_delta_hz": None,
    }


def main():
    outdir = Path(
        "/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/outputs_oracle_gt_token/_bandwidth_compare"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    noisy_dir = "/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/noisy/0"
    scratch_dir = "/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/outputs_oracle_gt_token/SenSE_CFM_Base_clean24k_enhancement_scratch_4000step"
    ft_dir = "/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/outputs_oracle_gt_token/SenSE_CFM_Base_clean24k_enhancement_ft_9000step/urgent2026_simulation_non_blind/0"

    # reuse existing enhanced maps if present
    scratch_json = outdir / "scratch_40000.json"
    ft_json = outdir / "ft_9000step.json"
    if scratch_json.exists():
        scratch = json.load(open(scratch_json))["per_file"]
        print("[reuse] scratch_40000.json", flush=True)
    else:
        scratch = bw_map(scratch_dir, "scratch")
    if ft_json.exists():
        ft = json.load(open(ft_json))["per_file"]
        print("[reuse] ft_9000step.json", flush=True)
    else:
        ft = bw_map(ft_dir, "ft")

    noisy = bw_map(noisy_dir, "noisy")
    with open(outdir / "noisy.json", "w") as f:
        nb = np.array(list(noisy.values()))
        json.dump(
            {
                "summary": {
                    "n": int(len(nb)),
                    "mean_hz": float(nb.mean()),
                    "median_hz": float(np.median(nb)),
                    "std_hz": float(nb.std()),
                    "min_hz": float(nb.min()),
                    "max_hz": float(nb.max()),
                    "lt_4k": float((nb < 4000).mean()),
                    "lt_6k": float((nb < 6000).mean()),
                    "lt_8k": float((nb < 8000).mean()),
                    "lt_10k": float((nb < 10000).mean()),
                    "ge_12k": float((nb >= 12000).mean()),
                },
                "per_file": noisy,
            },
            f,
        )

    common = sorted(set(noisy) & set(scratch) & set(ft))
    n = np.array([noisy[k] for k in common])
    s = np.array([scratch[k] for k in common])
    f = np.array([ft[k] for k in common])

    # report overall noisy bandwidth distribution
    print("\n=== noisy overall ===", flush=True)
    print(
        f"n={len(n)} mean={n.mean():.1f} median={np.median(n):.1f} "
        f"<4k={(n<4000).mean()*100:.1f}% <6k={(n<6000).mean()*100:.1f}% "
        f"<8k={(n<8000).mean()*100:.1f}% <10k={(n<10000).mean()*100:.1f}%",
        flush=True,
    )

    thresholds = [4000, 6000, 8000, 10000]
    report = {"noisy_overall": {
        "n": int(len(n)),
        "mean_hz": float(n.mean()),
        "median_hz": float(np.median(n)),
        "lt_4k": float((n < 4000).mean()),
        "lt_6k": float((n < 6000).mean()),
        "lt_8k": float((n < 8000).mean()),
        "lt_10k": float((n < 10000).mean()),
    }, "subsets": {}}

    for thr in thresholds:
        mask = n < thr
        nn, ss, ff = n[mask], s[mask], f[mask]
        if len(nn) == 0:
            continue
        ds, df_ = ss - nn, ff - nn
        # success: raised above threshold, or raised by >=1kHz, or raised toward fullband
        ok_s_thr = (ss >= thr).mean()
        ok_f_thr = (ff >= thr).mean()
        ok_s_8k = (ss >= 8000).mean()
        ok_f_8k = (ff >= 8000).mean()
        ok_s_10k = (ss >= 10000).mean()
        ok_f_10k = (ff >= 10000).mean()
        entry = {
            "threshold_hz": thr,
            "n_lowbw": int(mask.sum()),
            "pct_of_set": float(mask.mean()),
            "noisy_mean": float(nn.mean()),
            "scratch_mean": float(ss.mean()),
            "ft_mean": float(ff.mean()),
            "scratch_mean_delta": float(ds.mean()),
            "ft_mean_delta": float(df_.mean()),
            "scratch_median_delta": float(np.median(ds)),
            "ft_median_delta": float(np.median(df_)),
            "scratch_pct_raised": float((ds > 0).mean()),
            "ft_pct_raised": float((df_ > 0).mean()),
            "scratch_pct_ge_thr": float(ok_s_thr),
            "ft_pct_ge_thr": float(ok_f_thr),
            "scratch_pct_ge_8k": float(ok_s_8k),
            "ft_pct_ge_8k": float(ok_f_8k),
            "scratch_pct_ge_10k": float(ok_s_10k),
            "ft_pct_ge_10k": float(ok_f_10k),
            "scratch_better_than_ft_delta": float((ds > df_).mean()),
            "ft_better_than_scratch_delta": float((df_ > ds).mean()),
            "mean_delta_scratch_minus_ft": float((ds - df_).mean()),
        }
        report["subsets"][f"noisy_lt_{thr}"] = entry
        print(f"\n=== low-BW subset: noisy < {thr} Hz (n={mask.sum()}, {mask.mean()*100:.1f}%) ===", flush=True)
        print(f"  noisy mean:   {nn.mean():.1f}", flush=True)
        print(f"  scratch mean: {ss.mean():.1f}  Δ={ds.mean():+.1f}  raised={(ds>0).mean()*100:.1f}%  >=thr={ok_s_thr*100:.1f}%  >=8k={ok_s_8k*100:.1f}%  >=10k={ok_s_10k*100:.1f}%", flush=True)
        print(f"  ft mean:      {ff.mean():.1f}  Δ={df_.mean():+.1f}  raised={(df_>0).mean()*100:.1f}%  >=thr={ok_f_thr*100:.1f}%  >=8k={ok_f_8k*100:.1f}%  >=10k={ok_f_10k*100:.1f}%", flush=True)
        print(f"  scratch>ft on Δ: {(ds>df_).mean()*100:.1f}%   mean(Δs-Δf)={(ds-df_).mean():+.1f} Hz", flush=True)

    # also a "clearly low bandwidth" band: <8k which is common BWE definition for 16k content
    with open(outdir / "lowbw_uplift.json", "w") as fp:
        json.dump(report, fp, indent=2)
    print("\n[wrote]", outdir / "lowbw_uplift.json", flush=True)


if __name__ == "__main__":
    main()
