# Conda environments

The project is split into two user-level environments because the historical
Docker images use incompatible PyTorch/ESPnet stacks:

| Environment | Purpose | Main versions |
| --- | --- | --- |
| `dream-gsr-train` | Dream-GSR training, local model inference, and shared quality utilities | Python 3.10, PyTorch 2.8.0 + CUDA 12.8, torchaudio 2.8.0, Transformers 4.46.3, PEFT 0.10, W&B 0.30.0, ONNX Runtime GPU 1.23.2 |
| `dream-gsr-eval` | URGENT 2026 WER/CER/CAcc, RawNet3 speaker similarity, and evaluation metrics | Python 3.10, PyTorch 2.2.1 + CUDA 12.1, torchaudio 2.2.1, ESPnet 202412, Transformers 4.41.0 |

Both environments live under the user's existing Miniconda installation; no
environment is stored in the repository. Activate them with:

```bash
conda activate /hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-train
conda activate /hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-eval
```

The training environment includes a private `lib/ffmpeg6` compatibility
directory for TorchCodec 0.7.0. Its activation hook sets the required library
path; this is needed because the current Conda default channel ships FFmpeg 8
while TorchCodec 0.7.0 supports FFmpeg 4--7.

Run commands from the repository root. The test commands below disable Python
user-site packages so an unrelated `~/.local` installation cannot shadow the
environment:

```bash
PYTHONNOUSERSITE=1 python -c 'import torch, torchaudio; print(torch.__version__, torchaudio.__version__, torch.cuda.is_available())'
PYTHONNOUSERSITE=1 python -m pip check
PYTHONNOUSERSITE=1 pytest -q tests/test_native_audio_dlm.py tests/test_native_audio_ar.py tests/test_audio_backend.py
```

The evaluation environment uses the same pattern for its dependency and
metric checks. OWSM and RawNet3 weights are already under
`evaluation/espnet/`; UTMOS uses the checked-in Torch Hub cache and NISQA uses
`evaluation/NISQA/weights/` when that repository is present.

The project training entry point was also run on one A800 with the local demo
audio and the tiny Native AR smoke configuration for one optimizer step. It
saved a checkpoint and logged metrics to a local W&B offline run. For an
authenticated online run, activate `dream-gsr-train`, ensure the W&B API key is
available, and use the normal configs whose `report_to` is `wandb`.

The current host exposes eight NVIDIA A800 GPUs through `nvidia-smi`; both
PyTorch environments see all eight devices and successfully create CUDA
tensors. The installed wheels retain the CUDA runtimes used by the historical
Docker images and do not require a project-local Conda environment.
