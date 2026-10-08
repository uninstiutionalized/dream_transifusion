#!/usr/bin/env python3
"""URGENT effective-bandwidth + spectral rolloff: scratch60k vs official."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm.contrib.concurrent import process_map


def estimate_bandwidth(audio_path, threshold=-50.0, nfft=512, hop=256, sample_rate=16000):
    audio, fs = sf.read(str(audio_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    n_fft = int(nfft / sample_rate * fs)
    hop_length = max(int(hop / sample_rate * fs), 1)
    x = torch.from_numpy(np.asarray(audio, dtype=np.float64))[None, :]
    spec = torch.stft(
        x, n_fft=n_fft, hop_length=hop_length,
        window=torch.hann_window(n_fft), onesided=True, return_complex=True,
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


def spectral_rolloff_hz(audio_path, roll_percent=0.85, n_fft=2048, hop_length=512):
    """Frame-averaged spectral rolloff without librosa."""
    audio, fs = sf.read(str(audio_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    x = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    if x.numel() < n_fft:
        x = torch.nn.functional.pad(x, (0, n_fft - x.numel()))
    spec = torch.stft(
        x, n_fft=n_fft, hop_length=hop_length,
        window=torch.hann_window(n_fft), onesided=True, return_complex=True,
    )
    # (F, T)
    mag = spec.abs()
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / fs)
    cumsum = torch.cumsum(mag, dim=0)
    threshold = roll_percent * cumsum[-1]
    # first bin where cumsum >= threshold, per frame
    mask = cumsum >= threshold.unsqueeze(0)
    # argmax of mask gives first True index
    idx = mask.to(torch.int8).argmax(dim=0)
    return float(freqs[idx].mean().item())


def summarize(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_hz": float(arr.mean()),
        "median_hz": float(np.median(arr)),
        "std_hz": float(arr.std()),
        "p25_hz": float(np.percentile(arr, 25)),
        "p75_hz": float(np.percentile(arr, 75)),
        "ge_8k": float((arr >= 8000).mean()),
        "ge_10k": float((arr >= 10000).mean()),
        "ge_12k": float((arr >= 12000).mean()),
    }


def bw_map(dirpath, label):
    files = sorted(Path(dirpath).rglob("*.wav")) + sorted(Path(dirpath).rglob("*.flac"))
    print(f"[run bandwidth] {label}: {len(files)}", flush=True)
    bws = process_map(estimate_bandwidth, files, max_workers=16, chunksize=8, desc=f"bw:{label}")
    return {p.stem: float(v) for p, v in zip(files, bws)}, files


def _rolloff85(p):
    return spectral_rolloff_hz(p, 0.85)


def _rolloff95(p):
    return spectral_rolloff_hz(p, 0.95)


def ro_map(files, label, roll_percent=0.85):
    print(f"[run rolloff-{roll_percent}] {label}: {len(files)}", flush=True)
    fn = _rolloff85 if abs(roll_percent - 0.85) < 1e-6 else _rolloff95
    vals = process_map(fn, files, max_workers=16, chunksize=8, desc=f"ro{int(roll_percent*100)}:{label}")
    return {p.stem: float(v) for p, v in zip(files, vals)}


def main():
    outdir = Path("/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/outputs_oracle_gt_token/_bandwidth_compare")
    dirs = {
        "scratch_60000": "/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/outputs_oracle_gt_token/SenSE_CFM_Base_clean24k_enhancement_scratch_6000step",
        "official": "/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/outputs_oracle_gt_token/urgent2026_simulation_non_blind",
    }
    scratch40 = json.load(open(outdir / "scratch_40000.json"))["per_file"]
    noisy = json.load(open(outdir / "noisy.json"))["per_file"]

    metrics = {}
    for name, d in dirs.items():
        # reuse bw if present for this name with per_file
        cache = outdir / f"{name}.json"
        if cache.exists() and name == "scratch_60000":
            # may be incomplete from failed run; recompute always for safety if no rolloff
            cached = json.load(open(cache))
            if "rolloff85" in cached and "per_file" in cached:
                print(f"[reuse] {cache}", flush=True)
                files = sorted(Path(d).rglob("*.wav"))
                bw = cached["per_file"]
                ro85 = cached["rolloff85"]
                ro95 = cached["rolloff95"]
            else:
                bw, files = bw_map(d, name)
                ro85 = ro_map(files, name, 0.85)
                ro95 = ro_map(files, name, 0.95)
        else:
            bw, files = bw_map(d, name)
            ro85 = ro_map(files, name, 0.85)
            ro95 = ro_map(files, name, 0.95)

        bw_arr = np.array([bw[k] for k in bw])
        entry = {
            "urgent_bandwidth": {"summary": summarize(bw_arr), "per_file": bw},
            "spectral_rolloff_85": {"summary": summarize(np.array(list(ro85.values()))), "per_file": ro85},
            "spectral_rolloff_95": {"summary": summarize(np.array(list(ro95.values()))), "per_file": ro95},
        }
        metrics[name] = entry
        with open(outdir / f"{name}.json", "w") as f:
            json.dump({
                "summary": entry["urgent_bandwidth"]["summary"],
                "per_file": bw,
                "rolloff85_summary": entry["spectral_rolloff_85"]["summary"],
                "rolloff95_summary": entry["spectral_rolloff_95"]["summary"],
                "rolloff85": ro85,
                "rolloff95": ro95,
            }, f)

    print("\n=== OVERALL URGENT effective bandwidth ===", flush=True)
    rows = {
        "noisy": noisy,
        "official": metrics["official"]["urgent_bandwidth"]["per_file"],
        "scratch_40000": scratch40,
        "scratch_60000": metrics["scratch_60000"]["urgent_bandwidth"]["per_file"],
    }
    for name, m in rows.items():
        a = np.array(list(m.values()))
        print(f"{name:16s} mean={a.mean():8.1f} med={np.median(a):8.1f} >=8k={(a>=8000).mean()*100:5.1f}% >=10k={(a>=10000).mean()*100:5.1f}%", flush=True)

    print("\n=== OVERALL spectral rolloff 85% / 95% ===", flush=True)
    for name in ["official", "scratch_60000"]:
        s85 = metrics[name]["spectral_rolloff_85"]["summary"]
        s95 = metrics[name]["spectral_rolloff_95"]["summary"]
        print(f"{name:16s} ro85 mean={s85['mean_hz']:.1f} med={s85['median_hz']:.1f} | ro95 mean={s95['mean_hz']:.1f} med={s95['median_hz']:.1f}", flush=True)

    common = sorted(set(noisy) & set(rows["official"]) & set(rows["scratch_60000"]) & set(rows["scratch_40000"]))
    n = np.array([noisy[k] for k in common])
    o = np.array([rows["official"][k] for k in common])
    s6 = np.array([rows["scratch_60000"][k] for k in common])
    s4 = np.array([rows["scratch_40000"][k] for k in common])

    print("\n=== paired vs official (URGENT BW) ===", flush=True)
    d64 = s6 - o
    print(f"scratch60k - official: mean Δ={d64.mean():+.1f} Hz  med Δ={np.median(d64):+.1f}  scratch>off={(d64>0).mean()*100:.1f}%", flush=True)
    d40 = s4 - o
    print(f"scratch40k - official: mean Δ={d40.mean():+.1f} Hz  med Δ={np.median(d40):+.1f}  scratch>off={(d40>0).mean()*100:.1f}%", flush=True)

    o85 = np.array([metrics["official"]["spectral_rolloff_85"]["per_file"][k] for k in common])
    s85 = np.array([metrics["scratch_60000"]["spectral_rolloff_85"]["per_file"][k] for k in common])
    o95 = np.array([metrics["official"]["spectral_rolloff_95"]["per_file"][k] for k in common])
    s95 = np.array([metrics["scratch_60000"]["spectral_rolloff_95"]["per_file"][k] for k in common])
    print(f"rolloff85: scratch60k-official mean Δ={(s85-o85).mean():+.1f} Hz  scratch>off={((s85-o85)>0).mean()*100:.1f}%", flush=True)
    print(f"rolloff95: scratch60k-official mean Δ={(s95-o95).mean():+.1f} Hz  scratch>off={((s95-o95)>0).mean()*100:.1f}%", flush=True)

    report = {"overall": {}, "lowbw": {}}
    for name, m in rows.items():
        a = np.array([m[k] for k in common])
        report["overall"][name] = summarize(a)
    report["overall"]["paired_scratch60k_minus_official_bw"] = {
        "mean_delta": float(d64.mean()),
        "median_delta": float(np.median(d64)),
        "pct_higher": float((d64 > 0).mean()),
    }
    report["overall"]["paired_rolloff85"] = {
        "official_mean": float(o85.mean()),
        "scratch60k_mean": float(s85.mean()),
        "mean_delta": float((s85 - o85).mean()),
        "pct_higher": float(((s85 - o85) > 0).mean()),
    }
    report["overall"]["paired_rolloff95"] = {
        "official_mean": float(o95.mean()),
        "scratch60k_mean": float(s95.mean()),
        "mean_delta": float((s95 - o95).mean()),
        "pct_higher": float(((s95 - o95) > 0).mean()),
    }

    for thr in [4000, 6000, 8000]:
        mask = n < thr
        nn, oo, ss = n[mask], o[mask], s6[mask]
        ds, do = ss - nn, oo - nn
        print(f"\n=== low-BW noisy < {thr} Hz (n={mask.sum()}) ===", flush=True)
        print(f"  noisy={nn.mean():.1f}  official={oo.mean():.1f} (Δ={do.mean():+.1f})  scratch60k={ss.mean():.1f} (Δ={ds.mean():+.1f})", flush=True)
        print(f"  >=8k: off={(oo>=8000).mean()*100:.1f}%  s60={(ss>=8000).mean()*100:.1f}% | >=10k: off={(oo>=10000).mean()*100:.1f}%  s60={(ss>=10000).mean()*100:.1f}%", flush=True)
        print(f"  scratch>official on Δ: {(ds>do).mean()*100:.1f}%  mean(Δs-Δo)={(ds-do).mean():+.1f}", flush=True)
        report["lowbw"][f"lt_{thr}"] = {
            "n": int(mask.sum()),
            "noisy_mean": float(nn.mean()),
            "official_mean": float(oo.mean()),
            "scratch60k_mean": float(ss.mean()),
            "official_delta": float(do.mean()),
            "scratch60k_delta": float(ds.mean()),
            "official_ge_8k": float((oo >= 8000).mean()),
            "scratch60k_ge_8k": float((ss >= 8000).mean()),
            "official_ge_10k": float((oo >= 10000).mean()),
            "scratch60k_ge_10k": float((ss >= 10000).mean()),
            "scratch_better_delta_pct": float((ds > do).mean()),
            "mean_delta_scratch_minus_official": float((ds - do).mean()),
        }

    with open(outdir / "scratch60k_vs_official.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\n[wrote]", outdir / "scratch60k_vs_official.json", flush=True)


if __name__ == "__main__":
    main()
