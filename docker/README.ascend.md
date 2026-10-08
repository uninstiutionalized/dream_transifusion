# Ascend images

The host used for this port is an ARM64 Kunpeng server with eight Ascend
910B4 devices. `npu-smi` reports driver `24.1.t39.b010`; the validated user
space base is CANN 8.2.RC1 with `torch==2.6.0+cpu` and `torch_npu==2.6.0`.

The project uses four image roles on Ascend:

- `Dockerfile.ascend`: Dream-GSR training, inference, SenSE/S3Tokenizer, and
  CPU-backed quality metrics.
- `Dockerfile.espnet.ascend`: URGENT 2026 ESPnet ASR and speaker-similarity
  evaluation. It is based on the first image and deliberately omits CUDA-only
  `flash-attn` and CUDA ONNX Runtime.
- `Dockerfile.eval.ascend`: the quality-evaluation image. It contains the
  CANN ONNX Runtime provider together with DNSMOS, NISQA, UTMOS, RawNet3 and
  WavLM evaluation dependencies.
- `Dockerfile.eval.ascend.ort121`: an old compatibility variant that only
  downgrades ONNX Runtime CANN to 1.21.1. It is not part of the supported
  evaluation path and is no longer kept locally.

The validated registry tags for `vc` jobs are:

```text
hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6
hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2
hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2
hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-ort121
```

For current jobs, use `ascend-cfm-cann8.2-torch2.6` for CFM/Dream training
and Bridge training. Use `ascend-espnet-cann8.2` for ESPnet ASR and speaker
similarity. Use `eval-ascend-cann8.2-v2` for DNSMOS and the complete quality
evaluation path; its fastest DNSMOS route is the precompiled ACL OM backend
(`DNSMOS_BACKEND=om`). The `ort121` tag is retained in this historical list
only to document the old experiment; do not select it for new jobs.

The old CUDA-oriented `docker.v2.aispeech.com/...:v1.x` images belong to the
previous A-card environment. They are not valid replacements for the Ascend
images above.

Build with `docker/` as the context. This is important because the repository
contains large checkpoints and `runs/` artifacts that must not be sent to the
Docker daemon:

```bash
docker build --platform linux/arm64 \
  -f Dockerfile.ascend \
  -t dream-gsr:ascend-cfm-cann8.2-torch2.6 docker/

docker build --platform linux/arm64 \
  -f Dockerfile.espnet.ascend \
  -t dream-gsr:ascend-espnet-cann8.2 docker/
```

The image does not contain host driver devices. The Ascend Docker runtime must
be used at run time, and `ASCEND_VISIBLE_DEVICES` must name physical NPU IDs:

```bash
docker run --rm --runtime=ascend \
  -e ASCEND_VISIBLE_DEVICES=2 \
  -v "$PWD:/workspace/dream-gsr" \
  -w /workspace/dream-gsr \
  dream-gsr:ascend-cfm-cann8.2-torch2.6 \
  python -c 'import torch, torch_npu; print(torch.npu.is_available(), torch.npu.device_count())'
```

For distributed training, expose a comma-separated list, for example
`ASCEND_VISIBLE_DEVICES=2,3,4,5`, and launch with the corresponding number of
processes for direct Docker runs. For `vc` jobs, leave device visibility to the
scheduler; do not override `ASCEND_VISIBLE_DEVICES` with a fixed physical ID.
Do not use `CUDA_VISIBLE_DEVICES`, `--gpus`, or CUDA wheel names on
this host. The Python training, inference, token export, and evaluation entry
points resolve `auto` to NPU and keep CUDA as a compatibility path. CUDA-only
third-party demo scripts and fused kernels remain opt-in and are not used by
the Ascend entry points.

## `vc` 调度验证

This account can submit to `pdgpu-sjtu-ai`, `pdgpu-sjtu-share`, and
`pdgpu-sjtu-ezllm`; it does not have access to the old `pdgpu-a10` queue. The
following is the tested one-NPU smoke command (16 GiB is a practical minimum
for importing `torch_npu` and initializing a device). PyTorch uses logical NPU
`0` for the first allocated device, but its mounted physical ID need not be
`0`. Leave visibility unset in `vc`; a fixed `ASCEND_VISIBLE_DEVICES=0` can
fail with `halGetDeviceInfo` / error 507000 when a different card is allocated.
Direct `docker run` on the host can use a physical ID such as `2`.

```bash
vc submit \
  --partition pdgpu-sjtu-ai \
  --image hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6 \
  --job dream-gsr-ascend-smoke \
  --num-task 1 --cpu-per-task 4 --mem-per-task 16G --gpu-per-task 1 \
  --cmd 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; \
python -c "import torch, torch_npu; print(torch.npu.is_available(), torch.npu.device_count()); print(torch.ones(2, device=\"npu\"))"'
```

The command returns a generated job ID. Inspect it with:

```bash
vc list --job <JOB_ID> --show-all
vc info --job <JOB_ID>
vc logs --task <JOB_ID>-master-0 --lines 300
```

`vc` already wraps `--cmd` in `/bin/bash -c`; do not add another `bash -lc`
layer with nested quotes. The client also accepts the optional array-job
shorthand `JOB=1:1 /path/JOB.log` before `--cmd` (the equivalent explicit
single-task form above uses `--num-task 1` and omits it). The scheduler mounts
`/aistor/sjtu`, so the project path is available inside the submitted
container. For the ESPnet image, replace the image tag with
`ascend-espnet-cann8.2` in the same command.

## Full-model startup diagnostics

The training diagnostic keeps the selected recipe's full Dream-7B, semantic
encoder, tokenizer, batch size, LoRA, precision and degradation policy. It
generates synthetic audio and data-config overrides in a unique `tmp/` directory
without changing production manifests. Two optimizer steps and a saved
checkpoint are checked for finite outputs. The default command is a single-NPU
synthetic-data check; use `--production-data` for migrated manifests and
`--num-processes N` with `--gpu-per-task N` for local multi-NPU DDP.

```bash
vc submit \
  --partition pdgpu-sjtu-ai \
  --image hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6 \
  --job dream-gsr-full-model-startup \
  --num-task 1 --cpu-per-task 8 --mem-per-task 96G --gpu-per-task 1 \
  --dir /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr \
  --env PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
  --cmd 'set -e; source /usr/local/Ascend/ascend-toolkit/set_env.sh; \
timeout 20m python scripts/ascend_training_smoke.py \
--config configs/train_varlen_s3_sense_16k_whisper_lw_lora64_stage1.yaml --steps 2'
```

Use `configs/train_en75_mls25.yaml` for the WavTokenizer/WavLM recipe.
This queue limits requested host memory to 120 GiB per NPU; 96 GiB is the
startup diagnostic allocation, not a measured minimum.

Add `--production-data` to keep the recipe's real `data_config` while retaining
the two-step limit and isolated output directory. Without it, the command uses
generated fixtures and does not validate migrated corpus paths.

Each diagnostic artifact directory contains `controller.log` for the wrapper's
command, exit status, final result, or traceback; `train.log` for merged worker
output; and, for multi-NPU runs, `accelerate_logs/.../attempt_0/<rank>/` for each
rank's stdout and stderr. Training uses `accelerator.print`, so non-main-rank
stdout can be empty while its stderr and collective participation are recorded.

Four-NPU production data was verified for two optimizer steps by
`job-178962128897627298362-chenguanyu`. The final logging regression was verified
by `job-178962416275641013349-chenguanyu`; it completed with four processes,
finite loss, a populated optimizer checkpoint, merged logs, per-rank logs, and
the persisted controller success marker.

NPU dataloaders use `spawn` so workers do not inherit NPU/OpenMP locks from the
initialized model process. Filelist-backed clean/noise/RIR sources check three
sample paths before model loading and fail explicitly on missing audio, without
silently removing sources or substituting evaluation sets.

Mel/S3/Whisper spectral frontends run on CPU on this CANN version: complex
STFT is available but complex `abs` is not. Only the real-valued mel features
are sent to NPU; semantic encoders, target quantization, trainable projectors
and Dream forward/backward stay on NPU. The acoustic projector and Whisper
layer-mixture gradients remain enabled.
