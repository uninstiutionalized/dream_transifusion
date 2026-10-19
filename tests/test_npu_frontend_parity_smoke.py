"""Short Ascend-only parity smoke for the shared DSP operators.

This deliberately tests the frontend operators before loading any large model:
resampling, Whisper/S3 log-Mel and BigVGAN Mel must keep shapes and finite
values, and their FP32 NPU results must agree with the existing CPU references.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torchaudio.functional as AF
import torchaudio.transforms as AT

from enhance_dream.npu_spectral import NPUAudioFrontend
from enhance_transfusion.data import _bootstrap_sense_inference_modules

_bootstrap_sense_inference_modules()
from sense.model.modules import get_bigvgan_mel_spectrogram


def main() -> None:
    import whisper
    import s3tokenizer

    if not torch.npu.is_available():
        raise RuntimeError("Ascend NPU is required")
    torch.manual_seed(179)
    device = torch.device("npu")
    lengths = [12000, 16017, 24191]
    width = max(lengths)
    clean = torch.randn(len(lengths), width, device=device, dtype=torch.float32) * 0.1
    clean[0] *= 1e-3
    frontend = NPUAudioFrontend(device)

    reports = []
    for index, length in enumerate(lengths):
        row = clean[index, :length]
        resampled = frontend.resample(row, 24000, 16000)
        resampled_ref = AF.resample(row.cpu(), 24000, 16000)
        torch.testing.assert_close(resampled.cpu(), resampled_ref, atol=3e-5, rtol=3e-5)

        whisper_npu = frontend.whisper_log_mel(resampled)
        whisper_ref = whisper.log_mel_spectrogram(resampled_ref, n_mels=128)
        torch.testing.assert_close(whisper_npu.cpu(), whisper_ref, atol=2e-3, rtol=2e-4)

        s3_npu = frontend.s3_log_mel(resampled)
        s3_ref = s3tokenizer.log_mel_spectrogram(resampled_ref, device="cpu")
        torch.testing.assert_close(s3_npu.cpu(), s3_ref, atol=2e-3, rtol=2e-4)

        npu_bigvgan = frontend.bigvgan_mel(row)
        ref_bigvgan = get_bigvgan_mel_spectrogram(row.cpu()[None])[0]
        torch.testing.assert_close(npu_bigvgan.cpu(), ref_bigvgan, atol=2e-3, rtol=2e-4)
        npu_magnitude = frontend.mel_spectrogram(
            row,
            sample_rate=24000,
            n_fft=400,
            hop_length=160,
            win_length=400,
            n_mels=80,
            power=1.0,
            center=True,
        )
        ref_magnitude = AT.MelSpectrogram(
            sample_rate=24000,
            n_fft=400,
            hop_length=160,
            win_length=400,
            n_mels=80,
            power=1.0,
            center=True,
            normalized=False,
            norm=None,
        )(row.cpu()[None])[0]
        torch.testing.assert_close(npu_magnitude.cpu(), ref_magnitude, atol=2e-3, rtol=2e-4)
        for name, value in {
            "resampled": resampled,
            "whisper": whisper_npu,
            "s3": s3_npu,
            "bigvgan": npu_bigvgan,
            "magnitude_mel": npu_magnitude,
        }.items():
            if value.device.type != "npu" or not bool(torch.isfinite(value).all()):
                raise AssertionError(f"{name} left NPU or produced nonfinite values")
        reports.append({
            "samples": length,
            "resampled_shape": list(resampled.shape),
            "whisper_shape": list(whisper_npu.shape),
            "s3_shape": list(s3_npu.shape),
            "bigvgan_shape": list(npu_bigvgan.shape),
            "max_abs": {
                "resample": float((resampled.cpu() - resampled_ref).abs().max()),
                "whisper": float((whisper_npu.cpu() - whisper_ref).abs().max()),
                "s3": float((s3_npu.cpu() - s3_ref).abs().max()),
                "bigvgan": float((npu_bigvgan.cpu() - ref_bigvgan).abs().max()),
                "magnitude_mel": float((npu_magnitude.cpu() - ref_magnitude).abs().max()),
            },
        })

    output = Path("runs/npu_frontend_parity_smoke.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"device": str(device), "reports": reports}, indent=2) + "\n")
    print(json.dumps({"status": "ok", "output": str(output), "reports": reports}, indent=2), flush=True)


if __name__ == "__main__":
    main()
