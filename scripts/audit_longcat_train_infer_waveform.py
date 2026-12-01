#!/usr/bin/env python3
"""Audit LongCat train/inference waveform normalization and token parity."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from online_degrade_pairs.audio_file_dataset import convert_channels, load_audio
from enhance_dream.inference import _peak_normalize_waveform, _resample_waveform
from enhance_dream.longcat_semantic_target import LongCatSemanticTarget


HOME = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu")
NOISY = HOME / "CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy"
CLEAN = HOME / "CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean/0"
LONGCAT_ROOT = HOME / "CGY_WORK/code/LongCat-Audio-Codec"
LONGCAT_CKPT = LONGCAT_ROOT / "ckpts/LongCatAudioCodec_encoder.pt"


def _load(path: Path, target_rate: int) -> torch.Tensor:
    wav, sr = load_audio(path)
    wav = convert_channels(wav, 1)
    return _resample_waveform(wav, sr, target_rate).flatten()


def _encode(codec: LongCatSemanticTarget, wav: torch.Tensor) -> list[int]:
    wav = wav.to(codec.device)
    codes, lengths = codec.encode_wav_with_lengths(
        wav.unsqueeze(0), sample_rate=16000,
        valid_lengths=torch.tensor([wav.numel()], device=codec.device),
    )
    return codes[0, : int(lengths[0])].cpu().tolist()


def _compare(a: list[int], b: list[int]) -> dict[str, object]:
    n = min(len(a), len(b))
    return {
        "len_a": len(a), "len_b": len(b),
        "equal": a == b,
        "equal_fraction": float(sum(x == y for x, y in zip(a[:n], b[:n])) / max(1, n)),
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--ids", nargs="+", type=int, default=[1, 101, 509, 620, 1001, 1005])
    args = parser.parse_args()

    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(args.device)
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    codec = LongCatSemanticTarget(root=LONGCAT_ROOT, encoder_ckpt=LONGCAT_CKPT, device=device)

    rows = []
    with torch.inference_mode():
        for ident in args.ids:
            noisy_path = NOISY / f"fileid_{ident}.flac"
            clean_path = CLEAN / f"fileid_{ident}.flac"
            noisy_native, noisy_sr = load_audio(noisy_path)
            clean_native, clean_sr = load_audio(clean_path)
            noisy_native = convert_channels(noisy_native, 1)
            clean_native = convert_channels(clean_native, 1)

            # Dream training: source is resampled to 16 kHz, then normalized.
            noisy_dream_train = _peak_normalize_waveform(
                _resample_waveform(noisy_native, noisy_sr, 16000)
            ).flatten()
            # CFM training: clean/noisy are first made 24 kHz and normalized;
            # LongCat frontend then resamples the clean semantic source to 16 kHz.
            clean_cfm24 = _peak_normalize_waveform(
                _resample_waveform(clean_native, clean_sr, 24000)
            ).flatten()
            noisy_cfm24 = _peak_normalize_waveform(
                _resample_waveform(noisy_native, noisy_sr, 24000)
            ).flatten()
            clean_cfm16 = _resample_waveform(clean_cfm24, 24000, 16000)
            clean_raw16 = _resample_waveform(clean_native, clean_sr, 16000).flatten()
            clean_new_infer16 = clean_cfm16
            noisy_raw16 = _resample_waveform(noisy_native, noisy_sr, 16000).flatten()
            noisy_new_infer16 = noisy_dream_train

            train_clean = _encode(codec, clean_cfm16)
            new_clean = _encode(codec, clean_new_infer16)
            old_clean = _encode(codec, clean_raw16)
            train_noisy = _encode(codec, noisy_dream_train)
            new_noisy = _encode(codec, noisy_new_infer16)
            old_noisy = _encode(codec, noisy_raw16)
            rows.append({
                "id": ident,
                "sample_rates": {"clean": clean_sr, "noisy": noisy_sr},
                "peak": {
                    "clean_raw24": float(_resample_waveform(clean_native, clean_sr, 24000).abs().max()),
                    "noisy_raw24": float(_resample_waveform(noisy_native, noisy_sr, 24000).abs().max()),
                },
                "clean_cfm_train_vs_new_infer": _compare(train_clean, new_clean),
                "clean_old_raw_infer_vs_new_infer": _compare(old_clean, new_clean),
                "noisy_dream_train_vs_new_infer": _compare(train_noisy, new_noisy),
                "noisy_old_raw_infer_vs_new_infer": _compare(old_noisy, new_noisy),
                "token_lengths": {
                    "clean": len(new_clean), "noisy": len(new_noisy),
                },
            })
    result = {
        "status": "passed" if all(
            r["clean_cfm_train_vs_new_infer"]["equal"]
            and r["noisy_dream_train_vs_new_infer"]["equal"] for r in rows
        ) else "failed",
        "device": str(device),
        "waveform_rule": "resample to target rate, then per-file peak normalize",
        "longcat_scale": 32767.0,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("LONGCAT_TRAIN_INFER_WAVEFORM_AUDIT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
