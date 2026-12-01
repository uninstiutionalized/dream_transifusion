# Ascend device placement audit — 2026-11-17

The audit covers the Native Audio DLM/CFM path and the shared audio frontends on
the Ascend 910B4 container
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`.

## Result

The trainable semantic branch, acoustic branch, Whisper encoder/projector, S3
quantizer, CFM tensors, and gradients are on `npu:0` in the runtime audit. The
SenSE CFM training entry point always selects `NPUFrontendBatchProcessor`, so
its resampling, S3 Mel/quantization, and BigVGAN Mel are already NPU-resident.

The material CPU path is now restricted to an explicit parity/debug caller
that sets `data.spectral_device: cpu`. The canonical Native CFM and joint
configs both set `data.spectral_device: npu`; the shared default is also NPU.
The production entries are:

- `configs/transfusion/native_latent_cfm_cfm_only_20k40k_stage1.yaml`
- `configs/transfusion/native_latent_cfm_cfm_only_20k40k_stage2.yaml`
- `configs/transfusion/native_latent_cfm_joint_20k40k_stage1.yaml`
- `configs/transfusion/native_latent_cfm_joint_20k40k_stage2.yaml`

The previous CPU/NPU/optimized Native variants were redundant and have been
removed, so a new run cannot silently select an old frontend contract.

## Parity and timing evidence

The standalone frontend smoke is
`runs/npu_frontend_parity_smoke.json`. On three 0.5–1.0 second random waveform
lengths, the maximum absolute differences against the CPU references were:

- resampling: `8.94e-8`
- Whisper log-Mel: `6.32e-6`
- S3 log-Mel: `6.32e-6`
- BigVGAN log-Mel: `9.54e-7`
- magnitude Mel: `2.86e-6`

The matched Native 162M frontend/full-step probe is under
`runs/device_audit_native_cpu_vs_npu_frontend_20261117b/`. It used one NPU,
the first fixed 40×10-second batch, and two measured updates after warmup:

| path | frontend | full update |
| --- | ---: | ---: |
| CPU spectral DSP | 2.671 s | 6.435 s |
| NPU spectral DSP | 0.405 s | 4.147 s |

The NPU path was about 35.6% faster per update. Its continuous feature parity
was within the existing acceptance thresholds (`clean_mel` max error
`2.82e-3`, `noisy_mel` `2.18e-3`) and it differed in only 1 of 20,000 valid S3
codes. The corresponding `devices_fast_all_rank0.json` records every frontend
output and model input on `npu:0`.

## CPU operations that remain intentional

Audio file decoding, online degradation, manifest/length bookkeeping, metric
aggregation, checkpoint loading/saving, and final WAV/NumPy export remain on
CPU. Fixed filter-bank and resampler-kernel construction also occurs once on
CPU and is copied to NPU; it is not a per-batch fallback. DNSMOS CPU ONNX is an
evaluation backend by design.

Length `.item()/.tolist()` calls used for variable-length metadata and host
arguments to CANN FlashAttention are synchronization overhead, but they do not
move activation tensors or model computation to CPU. The current Native config
uses fixed-length regular attention, so the packed varlen metadata path is not
active there.

## Checks

`pytest -q tests/test_ascend_spectral_frontends.py tests/test_transfusion_a800_alignment.py`
passed (`14 passed`), and `tests/test_npu_frontend_parity_smoke.py` completed with
status `ok`.

## Dream+DiT local four-card verification

The queued VC runtime test was deleted (`job-179490701368191774150-chenguanyu`).
The replacement ran in the local Ascend container using physical NPU 1–4; NPU 0
had an unrelated small process and NPU 6–7 were occupied by vLLM. The container
was the same CANN 8.2 / PyTorch 2.6 image listed above.

The shared device, Whisper/S3 frontend, and inference-backend pytest suites all
passed. The standalone parity smoke reported maximum CPU/NPU errors of
`8.94e-8` for resampling, `6.32e-6` for Whisper and S3 log-Mel, `9.54e-7` for
BigVGAN Mel, and `2.86e-6` for magnitude Mel.

For the actual Dream+DiT path, a short single-card training step used the local
Dream-v0-Instruct-7B checkpoint with a Mel-only condition. The frozen Dream
backbone, NPU Mel frontend, condition projector, and audio head were all on
`npu:0`; the loss was finite (`11.92599`), forward time was `2.024 s`, and
backward time was `0.213 s`. The same configuration was then run by four
independent local processes on NPU 1–4. All four ranks completed a finite
forward with zero placement violations; rank load/forward wall times were
`107.12 s`, `115.26 s`, `95.02 s`, and `97.53 s` respectively.

This validates the base Dream+DiT runtime and the shared NPU frontends. It does
not claim that the Mel-only smoke measures the production Whisper/WavLM model;
those encoder paths were separately covered by the NPU frontend tests above.
