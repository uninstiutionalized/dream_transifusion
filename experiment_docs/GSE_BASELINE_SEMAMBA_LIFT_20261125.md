# GSE baseline model acquisition and URGENT status (2026-11-25)

## Scope

This note records the acquisition and local inference readiness for SEMamba, RT-SEMamba (the realtime SEMamba implementation), LIFT-SE-U, and NVIDIA RE-USE. The fixed URGENT input required for any eventual batch run is:

`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`

## SEMamba

- Official repository: https://github.com/RoyChao19477/SEMamba
- Local source: `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/gse_baseline/semamba`
- Official checkpoint files included by the repository:
  - `ckpts/SEMamba_advanced.pth` (8.8 MB)
  - `ckpts/vd.pth` (8.8 MB, VCTK-Demand + DNS-2020 model)
  - `ckpts/pretrained_discriminator.pth`
- Official inference entry point: `inference.py`; model config: `recipes/SEMamba_advanced/SEMamba_advanced.yaml`.
- The upstream code requires CUDA `selective_scan_cuda` through Mamba-SSM. Import smoke on the local Ascend host reaches that dependency and fails with `ModuleNotFoundError: selective_scan_cuda`; this is an upstream CUDA kernel dependency and has not been silently replaced by a CPU implementation.
- Conda specification: `gse_baseline/environments/semamba_infer.yml` (intended environment name `semamba_infer`). A separate environment clone is still being prepared; the existing DAC_NPU environment is not recorded as the final SEMamba environment.

## RT-SEMamba / realtime reuse

- Official repository: https://github.com/RoyChao19477/RT-SEMamba
- Local source: `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/gse_baseline/rt-semamba`
- Official checkpoints included by the repository:
  - `ckpts/g_00259000.pth` (11 MB)
  - `ckpts/g_00766000.pth` (4.1 MB)
- Inference entry points: `inference.py`, `inference_KD1.sh`, `inference_KD8.sh`; realtime streaming entry point: `rt_enhance.py`.
- It shares the upstream Mamba CUDA selective-scan dependency; a local import/run therefore has the same Ascend blocker until an Ascend implementation or compatible CPU fallback is selected.
- Conda specification: `gse_baseline/environments/rt_semamba_infer.yml` (intended environment name `rt_semamba_infer`).

## NVIDIA RE-USE

- Official code/model Hugging Face repository: https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE
- Local code: `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/gse_baseline/reuse`
- Local model download target: `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/gse_baseline/reuse/official_model`
- Upstream code is present (`inference.py`, `models/`, `recipes/`); the complete official model file is `official_model/model.safetensors` (38,592,940 bytes, SHA-256 `06badaf4029b297f97f7fe48d62990b48d5482608210df577354e0d4e0ed70e1`). It was retrieved through the NVIDIA ModelScope mirror `https://www.modelscope.cn/nv-community/NVIDIA-NemotronLabs-RE-USE` because the Hugging Face Xet endpoint is reset from this host.
- `official_model/inference_local.py` loads the local safetensors file and accepts `--device cpu` or `--device npu:0`; missing fused `mamba_ssm` uses the repository's pure-PyTorch reference recurrence. A CPU 0.05-second smoke reached the model but was stopped after 7 minutes due to the unfused reference path. Single-NPU smoke `job-179562165344861386923-chenguanyu` is pending VC placement; no URGENT inference or metric is claimed until it completes.
- Conda specification: `gse_baseline/environments/reuse_infer.yml` (intended environment name `reuse_infer`).

## LIFT-SE-U

A public repository or checkpoint could not be identified. GitHub repository/API searches for `LIFT-SE-U`, `LIFT-SE`, and speech-enhancement variants returned no relevant implementation, and Hugging Face model searches returned no matching speech-enhancement model. No local directory, fabricated checkpoint, or unverified third-party implementation was created. A paper URL, author link, or checkpoint URL is needed to continue this model.

## URGENT inference/evaluation

No model has been marked as successfully run on URGENT yet. SEMamba and RT-SEMamba stop at the upstream `selective_scan_cuda` import on this Ascend host; RE-USE has its verified official safetensors file but is pending the NPU smoke above; LIFT-SE-U has no verified public source. Consequently no quality/ASR metric file is reported for these four models. The repository's existing evaluation entry point, when an enhanced WAV directory is available, is `scripts/eval_quality_ascend.py` under the project root using the documented `eval-ascend-cann8.2-v2` image.
