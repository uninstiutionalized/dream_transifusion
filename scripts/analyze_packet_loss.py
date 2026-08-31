#!/usr/bin/env python3
"""Heuristically detect URGENT-style packet loss (20 ms zeroed packets) and compare dirs."""
from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm.contrib.concurrent import process_map

PACKET_MS = 20


@dataclass
class PacketLossStats:
    n_packets: int
    n_lost_packets: int
    lost_ratio: float
    n_gaps: int
    total_lost_ms: float
    mean_gap_ms: float
    max_gap_ms: float


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, fs = sf.read(str(path), always_2d=True)
    return audio[:, 0].astype(np.float64), int(fs)


def packet_energies(audio: np.ndarray, fs: int, packet_ms: int = PACKET_MS) -> np.ndarray:
    packet_len = max(int(round(fs * packet_ms / 1000.0)), 1)
    n_packets = int(np.ceil(len(audio) / packet_len))
    padded = np.pad(audio, (0, n_packets * packet_len - len(audio)))
    frames = padded.reshape(n_packets, packet_len)
    return np.sqrt(np.mean(frames * frames, axis=1))


def detect_lost_packets(
    audio: np.ndarray,
    fs: int,
    packet_ms: int = PACKET_MS,
    abs_rms: float = 1e-4,
    rel_ratio: float = 0.02,
    min_neighbor_packets: int = 3,
) -> np.ndarray:
    """Return boolean mask over 20 ms packets flagged as packet-loss gaps."""
    energies = packet_energies(audio, fs, packet_ms)
    n_packets = len(energies)
    if n_packets == 0:
        return np.zeros(0, dtype=bool)

    # Speech-level reference from non-silent packets.
    ref = np.percentile(energies[energies > abs_rms], 50) if np.any(energies > abs_rms) else energies.max()
    if ref <= 0:
        ref = 1e-12
    rel_thr = max(abs_rms, ref * rel_ratio)

    lost = energies <= rel_thr

    # Drop isolated single-packet dips that are likely not URGENT hard zeros.
    if n_packets >= 3:
        keep = lost.copy()
        for i in range(n_packets):
            if not lost[i]:
                continue
            left = energies[max(0, i - min_neighbor_packets) : i]
            right = energies[i + 1 : min(n_packets, i + 1 + min_neighbor_packets)]
            neigh = np.concatenate([left, right]) if len(left) + len(right) else np.array([])
            if len(neigh) == 0:
                keep[i] = False
                continue
            # Require a strong drop vs local speech context.
            if energies[i] > 0.1 * np.median(neigh[neigh > abs_rms]) if np.any(neigh > abs_rms) else False:
                keep[i] = False
        lost = keep

    return lost


def stats_from_mask(lost: np.ndarray, packet_ms: int = PACKET_MS) -> PacketLossStats:
    n_packets = int(len(lost))
    n_lost = int(lost.sum())
    if n_lost == 0:
        return PacketLossStats(
            n_packets=n_packets,
            n_lost_packets=0,
            lost_ratio=0.0,
            n_gaps=0,
            total_lost_ms=0.0,
            mean_gap_ms=0.0,
            max_gap_ms=0.0,
        )

    gaps = []
    run = 0
    for flag in lost:
        if flag:
            run += 1
        elif run:
            gaps.append(run)
            run = 0
    if run:
        gaps.append(run)

    gap_ms = [g * packet_ms for g in gaps]
    return PacketLossStats(
        n_packets=n_packets,
        n_lost_packets=n_lost,
        lost_ratio=float(n_lost / max(n_packets, 1)),
        n_gaps=len(gaps),
        total_lost_ms=float(sum(gap_ms)),
        mean_gap_ms=float(np.mean(gap_ms)),
        max_gap_ms=float(max(gap_ms)),
    )


def analyze_file(path: Path) -> dict:
    audio, fs = load_mono(path)
    lost = detect_lost_packets(audio, fs)
    st = stats_from_mask(lost)
    return {"file": path.stem, **asdict(st)}


def collect_files(root: Path) -> list[Path]:
    files = sorted(root.rglob("*.flac")) + sorted(root.rglob("*.wav"))
    return files


def summarize(records: list[dict]) -> dict:
    if not records:
        return {}
    keys = [
        "n_lost_packets",
        "lost_ratio",
        "n_gaps",
        "total_lost_ms",
        "mean_gap_ms",
        "max_gap_ms",
    ]
    out = {"n_files": len(records), "n_with_packet_loss": 0}
    for k in keys:
        vals = np.array([r[k] for r in records], dtype=np.float64)
        out[k] = {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "sum": float(vals.sum()) if k in {"n_lost_packets", "n_gaps", "total_lost_ms"} else None,
        }
    out["n_with_packet_loss"] = int(sum(r["n_lost_packets"] > 0 for r in records))
    out["fraction_with_packet_loss"] = float(out["n_with_packet_loss"] / len(records))
    return out


def parse_gt_indices(aug: str) -> set[int]:
    m = re.search(r"packet_loss\(packet_loss_indices=(\[.*?\]),packet_duration_ms=", aug)
    if not m:
        return set()
    return set(ast.literal_eval(m.group(1)))


def evaluate_on_meta(meta_tsv: Path, audio_root: Path, max_files: int = 500) -> dict:
    rows = []
    with open(meta_tsv) as f:
        headers = f.readline().strip().split("\t")
        for line in f:
            rows.append(dict(zip(headers, line.strip().split("\t"))))
    rows = [r for r in rows if "packet_loss" in r.get("augmentation", "")]
    rows = rows[:max_files]

    tp = fp = fn = 0
    for row in rows:
        uid = row["id"]
        gt = parse_gt_indices(row["augmentation"])
        path = audio_root / f"{uid}.flac"
        if not path.exists():
            continue
        audio, fs = load_mono(path)
        pred = set(np.flatnonzero(detect_lost_packets(audio, fs)).tolist())
        tp += len(gt & pred)
        fp += len(pred - gt)
        fn += len(gt - pred)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n_eval_files": len(rows),
        "tp_packets": tp,
        "fp_packets": fp,
        "fn_packets": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def non_gap_median_rms(audio: np.ndarray, fs: int, lost: np.ndarray, packet_ms: int = PACKET_MS) -> float:
    energies = packet_energies(audio, fs, packet_ms)
    if len(energies) == 0:
        return 1e-8
    if len(lost) == len(energies):
        keep = energies[~lost]
    else:
        keep = energies
    keep = keep[keep > 1e-8]
    if len(keep) == 0:
        keep = energies[energies > 1e-8]
    if len(keep) == 0:
        return 1e-8
    return float(max(np.median(keep), 1e-8))


def gap_region_rms_time(
    audio: np.ndarray, fs: int, lost: np.ndarray, packet_ms: int = PACKET_MS
) -> float:
    packet_len = max(int(round(fs * packet_ms / 1000.0)), 1)
    if not lost.any():
        return 0.0
    vals = []
    for idx, flag in enumerate(lost):
        if not flag:
            continue
        start = idx * packet_len
        end = min(start + packet_len, len(audio))
        chunk = audio[start:end]
        vals.append(float(np.sqrt(np.mean(chunk * chunk))))
    return float(np.mean(vals)) if vals else 0.0


def gap_region_rms_on_times(
    audio: np.ndarray,
    fs: int,
    lost: np.ndarray,
    ref_fs: int,
    packet_ms: int = PACKET_MS,
) -> float:
    """Measure RMS in the same absolute time slots as `lost` defined at ref_fs."""
    if not lost.any():
        return 0.0
    vals = []
    ref_packet_len = max(int(round(ref_fs * packet_ms / 1000.0)), 1)
    for idx, flag in enumerate(lost):
        if not flag:
            continue
        start = int(round(idx * ref_packet_len * fs / ref_fs))
        end = int(round((idx + 1) * ref_packet_len * fs / ref_fs))
        end = min(max(end, start + 1), len(audio))
        chunk = audio[start:end]
        if len(chunk) == 0:
            continue
        vals.append(float(np.sqrt(np.mean(chunk * chunk))))
    return float(np.mean(vals)) if vals else 0.0


def gap_region_rms(audio: np.ndarray, fs: int, lost: np.ndarray, packet_ms: int = PACKET_MS) -> float:
    return gap_region_rms_time(audio, fs, lost, packet_ms)


def find_audio(root: Path, uid: str) -> Path | None:
    for ext in (".flac", ".wav"):
        p = root / f"{uid}{ext}"
        if p.exists():
            return p
    hits = list(root.glob(f"**/{uid}.flac")) + list(root.glob(f"**/{uid}.wav"))
    return hits[0] if hits else None


def compare_pair(
    noisy_records: list[dict], enh_records: list[dict], noisy_root: Path, enh_root: Path
) -> dict:
    noisy_map = {r["file"]: r for r in noisy_records}
    enh_map = {r["file"]: r for r in enh_records}
    common = sorted(set(noisy_map) & set(enh_map))
    deltas = []
    gap_fill = []
    improved = same = worse = 0
    for uid in common:
        n = noisy_map[uid]
        e = enh_map[uid]
        d_lost = e["n_lost_packets"] - n["n_lost_packets"]
        d_ms = e["total_lost_ms"] - n["total_lost_ms"]
        fill_ratio = None
        if n["n_lost_packets"] > 0:
            noisy_path = find_audio(noisy_root, uid)
            enh_path = find_audio(enh_root, uid)
            if noisy_path and enh_path:
                noisy_audio, fs_n = load_mono(noisy_path)
                enh_audio, fs_e = load_mono(enh_path)
                lost = detect_lost_packets(noisy_audio, fs_n)
                if lost.any() and float(lost.mean()) < 0.9:
                    dur_n = len(noisy_audio) / fs_n
                    dur_e = len(enh_audio) / fs_e
                    dur = min(dur_n, dur_e)
                    noisy_audio = noisy_audio[: int(dur * fs_n)]
                    enh_audio = enh_audio[: int(dur * fs_e)]
                    noisy_gap_rms = gap_region_rms_time(noisy_audio, fs_n, lost)
                    enh_gap_rms = gap_region_rms_on_times(enh_audio, fs_e, lost, fs_n)
                    ref_rms = non_gap_median_rms(noisy_audio, fs_n, lost)
                    fill_ratio = enh_gap_rms / ref_rms
                    noisy_gap_vs_ref = noisy_gap_rms / ref_rms
                    gap_fill.append(
                        {
                            "file": uid,
                            "noisy_gap_rms": noisy_gap_rms,
                            "enh_gap_rms": enh_gap_rms,
                            "ref_rms": ref_rms,
                            "noisy_gap_vs_ref": noisy_gap_vs_ref,
                            "fill_ratio": fill_ratio,
                        }
                    )
                    fill_ratio = float(fill_ratio)
        deltas.append(
            {
                "file": uid,
                "delta_lost_packets": d_lost,
                "delta_lost_ms": d_ms,
                "noisy_lost_packets": n["n_lost_packets"],
                "enh_lost_packets": e["n_lost_packets"],
                "noisy_lost_ms": n["total_lost_ms"],
                "enh_lost_ms": e["total_lost_ms"],
                "gap_fill_ratio": fill_ratio,
            }
        )
        if d_lost < 0:
            improved += 1
        elif d_lost > 0:
            worse += 1
        else:
            same += 1

    arr_packets = np.array([d["delta_lost_packets"] for d in deltas], dtype=np.float64)
    arr_ms = np.array([d["delta_lost_ms"] for d in deltas], dtype=np.float64)
    noisy_only = [d for d in deltas if d["noisy_lost_packets"] > 0]
    arr_packets_noisy = np.array([d["delta_lost_packets"] for d in noisy_only], dtype=np.float64)
    arr_ms_noisy = np.array([d["delta_lost_ms"] for d in noisy_only], dtype=np.float64)

    fill_arr = np.array([g["fill_ratio"] for g in gap_fill], dtype=np.float64)
    noisy_ref_arr = np.array([g["noisy_gap_vs_ref"] for g in gap_fill], dtype=np.float64)
    valid = np.isfinite(fill_arr) & np.isfinite(noisy_ref_arr)
    fill_arr = np.clip(fill_arr[valid], 0, 10)
    noisy_ref_arr = noisy_ref_arr[valid]
    return {
        "n_common": len(common),
        "improved": improved,
        "same": same,
        "worse": worse,
        "mean_delta_lost_packets": float(arr_packets.mean()) if len(arr_packets) else 0.0,
        "mean_delta_lost_ms": float(arr_ms.mean()) if len(arr_ms) else 0.0,
        "median_delta_lost_packets": float(np.median(arr_packets)) if len(arr_packets) else 0.0,
        "median_delta_lost_ms": float(np.median(arr_ms)) if len(arr_ms) else 0.0,
        "gap_fill_on_noisy_detected_gaps": {
            "n": len(gap_fill),
            "n_valid": len(fill_arr),
            "mean_noisy_gap_vs_ref": float(noisy_ref_arr.mean()) if len(noisy_ref_arr) else None,
            "mean_enh_gap_vs_ref": float(fill_arr.mean()) if len(fill_arr) else None,
            "median_enh_gap_vs_ref": float(np.median(fill_arr)) if len(fill_arr) else None,
            "mean_gain_vs_ref": float((fill_arr - noisy_ref_arr).mean()) if len(fill_arr) else None,
            "fraction_enh_below_ref": float((fill_arr < 1.0).mean()) if len(fill_arr) else None,
            "fraction_enh_above_0.1_ref": float((fill_arr > 0.1).mean()) if len(fill_arr) else None,
            "fraction_enh_above_0.3_ref": float((fill_arr > 0.3).mean()) if len(fill_arr) else None,
        },
        "subset_noisy_has_loss": {
            "n": len(noisy_only),
            "mean_delta_lost_packets": float(arr_packets_noisy.mean()) if len(noisy_only) else 0.0,
            "mean_delta_lost_ms": float(arr_ms_noisy.mean()) if len(noisy_only) else 0.0,
            "improved": int(sum(d["delta_lost_packets"] < 0 for d in noisy_only)),
            "same": int(sum(d["delta_lost_packets"] == 0 for d in noisy_only)),
            "worse": int(sum(d["delta_lost_packets"] > 0 for d in noisy_only)),
        },
        "top_improved": sorted(deltas, key=lambda x: x["delta_lost_packets"])[:10],
        "top_worse": sorted(deltas, key=lambda x: x["delta_lost_packets"], reverse=True)[:10],
    }


def run_dir(label: str, root: Path, workers: int) -> tuple[list[dict], dict]:
    files = collect_files(root)
    print(f"[run] {label}: {len(files)} files", flush=True)
    records = process_map(analyze_file, files, max_workers=workers, chunksize=16, desc=label)
    return records, summarize(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noisy_dir", type=Path, required=True)
    parser.add_argument("--enh_dir", type=Path, required=True)
    parser.add_argument("--enh_label", type=str, default="enhanced")
    parser.add_argument("--out_json", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--calibrate_meta",
        type=Path,
        default=None,
        help="Optional meta.tsv + audio dir for detector sanity check",
    )
    parser.add_argument("--calibrate_audio_root", type=Path, default=None)
    args = parser.parse_args()

    out = {"noisy_dir": str(args.noisy_dir), "enh_dir": str(args.enh_dir), "enh_label": args.enh_label}

    if args.calibrate_meta and args.calibrate_audio_root:
        out["calibration"] = evaluate_on_meta(args.calibrate_meta, args.calibrate_audio_root)
        print("[calibration]", json.dumps(out["calibration"], indent=2), flush=True)

    noisy_records, noisy_summary = run_dir("noisy", args.noisy_dir, args.workers)
    enh_records, enh_summary = run_dir(args.enh_label, args.enh_dir, args.workers)
    comparison = compare_pair(noisy_records, enh_records, args.noisy_dir, args.enh_dir)

    out.update(
        {
            "noisy_summary": noisy_summary,
            "enh_summary": enh_summary,
            "comparison": comparison,
            "noisy_per_file": {r["file"]: r for r in noisy_records},
            "enh_per_file": {r["file"]: r for r in enh_records},
        }
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ["calibration", "noisy_summary", "enh_summary", "comparison"] if k in out}, indent=2))


if __name__ == "__main__":
    main()
