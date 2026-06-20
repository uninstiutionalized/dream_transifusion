---
name: docker-run-python
description: >-
  Run Python commands and scripts inside the SenSE Docker image on this HPC
  cluster. Use when the user asks to docker run python, run inference/eval in
  Docker, launch GPU jobs, or execute SenSE scripts in the container environment.
---

# Docker Run Python (SenSE / HPC)

## Image and project

| Item | Value |
|------|-------|
| Image | `docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2` |
| Project root | `/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE` |
| Dockerfile | `docker/Dockerfile` (based on `f5tts:v1.0`; adds whisper, s3tokenizer, s3prl, wespeaker) |

Code is auto-mounted on the cluster — **no need to bind-mount the repo**. Only mount shared storage paths for data/checkpoints.

## Standard one-off command (CPU or GPU)

Run from the project root on the host. Set `-w "$PWD"` so relative paths (`ckpts/`, `outputs/`, `scripts/`) resolve correctly.

```bash
cd /hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE

docker run --rm \
  -w "$PWD" \
  -v /hpc_stor03:/hpc_stor03 \
  -v /aistor:/aistor \
  -u "$(id -u):$(id -g)" \
  docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2 \
  python src/sense/eval/intrusive_se_metrics.py \
    --testset_dir outputs/clip-0.1 \
    --gt_dir /hpc_stor03/sjtu_home/yiwei.guo/datasets/VCTK-GSR-test/clean \
    --json_path outputs/clip-0.1/_intrusive.json \
    --csv_path outputs/clip-0.1/_intrusive.csv
```

Add GPU when needed:

```bash
docker run --gpus all --rm \
  -w "$PWD" \
  -v /hpc_stor03:/hpc_stor03 \
  -v /aistor:/aistor \
  -u "$(id -u):$(id -g)" \
  -e CUDA_VISIBLE_DEVICES=5 \
  docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2 \
  python scripts/vctk_gsr_batch_infer.py \
    --data_root /hpc_stor03/sjtu_home/yiwei.guo/datasets/VCTK-GSR-test \
    --output_root outputs \
    --dist_types clip-0.1 \
    --llm_ckpt_file ckpts/SenSE_Base/SenSE_LLM.safetensors \
    --fm_ckpt_file ckpts/SenSE_Base/SenSE_CFM.safetensors
```

## Required flags (always include)

| Flag | Why |
|------|-----|
| `-w "$PWD"` | Working dir = project root; relative ckpt/script paths work |
| `-v /hpc_stor03:/hpc_stor03` | Datasets, outputs, checkpoints on shared storage |
| `-v /aistor:/aistor` | Alternate mount path used by this cluster |
| `-u "$(id -u):$(id -g)"` | Write outputs as host user (avoid root-owned files) |
| `--rm` | Remove container after exit (one-off jobs) |

## Optional flags

| Flag | When |
|------|------|
| `--gpus all` | CUDA inference/training |
| `-e CUDA_VISIBLE_DEVICES=N` | Pin to one GPU (e.g. 5, 6, 7) |
| `-e HF_ENDPOINT=https://hf-mirror.com` | HuggingFace download mirror (batch launchers use this) |
| `bash -lc '...'` | Multi-command or shell logic inside container |

## Long-running / background jobs

Use `nohup` on the **host**, not inside Docker. Pattern from `scripts/launch_vctk_gsr.sh`:

```bash
LOGDIR="logs/my_job_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"

nohup docker run --gpus all --rm \
  -w "$PROJECT" \
  -v /hpc_stor03:/hpc_stor03 \
  -v /aistor:/aistor \
  -u "$(id -u):$(id -g)" \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e CUDA_VISIBLE_DEVICES=5 \
  docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2 \
  python scripts/vctk_gsr_batch_infer.py ... \
  > "${LOGDIR}/gpu5.log" 2>&1 &

echo "pid=$! log=${LOGDIR}/gpu5.log"
```

Monitor: `tail -f logs/.../gpu5.log`

For multi-GPU parallelism, launch **one container per GPU** with different `CUDA_VISIBLE_DEVICES` and split `--dist_types` (see `scripts/launch_vctk_gsr.sh`, `scripts/launch_vctk_gsr_oracle_token.sh`).

## Interactive shell

```bash
docker run --gpus all -it --rm \
  -w "$PWD" \
  -v /hpc_stor03:/hpc_stor03 \
  -v /aistor:/aistor \
  -u "$(id -u):$(id -g)" \
  docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2 \
  bash
```

Then run `python ...` inside the container.

## Common SenSE commands

**Full pipeline inference (LLM + CFM):**
```bash
python scripts/vctk_gsr_batch_infer.py \
  --data_root /hpc_stor03/sjtu_home/yiwei.guo/datasets/VCTK-GSR-test \
  --output_root outputs \
  --dist_types clip-0.1 \
  --llm_ckpt_file ckpts/SenSE_Base/SenSE_LLM.safetensors \
  --fm_ckpt_file ckpts/SenSE_Base/SenSE_CFM.safetensors \
  --save_sample_rate 16000 --nfestep 8 --cfg_strength 0.5 --seed 0
```

**Oracle-token CFM (no LLM, GT S3 tokens from clean audio):**
```bash
python scripts/vctk_gsr_oracle_token_infer.py \
  --data_root /hpc_stor03/sjtu_home/yiwei.guo/datasets/VCTK-GSR-test \
  --clean_dir clean \
  --output_root outputs_oracle_gt_token \
  --dist_types clip-0.1 \
  --fm_ckpt_file ckpts/SenSE_Base/SenSE_CFM.safetensors
```

**Intrusive eval (CPU-only, no GPU flag needed):**
```bash
python src/sense/eval/intrusive_se_metrics.py \
  --testset_dir outputs/clip-0.1 \
  --gt_dir /hpc_stor03/sjtu_home/yiwei.guo/datasets/VCTK-GSR-test/clean \
  --json_path outputs/clip-0.1/_intrusive.json \
  --csv_path outputs/clip-0.1/_intrusive.csv
```

**Speaker similarity (SIM, GPU):**
```bash
PYTHONPATH=src python src/sense/eval/eval_metrics.py \
  -e sim \
  -m path/to/meta.scp \
  -g outputs/noise-demand \
  -n 1
```
Uses `ckpts/wavlm_large_finetune.pth`. Requires host cache: `~/.cache/s3prl/download/...wavlm_large.pt` and `~/.cache/torch/hub/s3prl_s3prl_main/hubconf.py`.

## Agent checklist

When asked to run Python in Docker on this project:

1. `cd` to project root before `docker run`
2. Use the SenSE image above unless user specifies another tag
3. Include volume mounts + `-u $(id -u):$(id -g)` + `-w "$PWD"`
4. Add `--gpus all` + `CUDA_VISIBLE_DEVICES` only for GPU workloads
5. Prefer existing scripts under `scripts/` over ad-hoc one-liners
6. For jobs > few minutes, use `nohup ... &` and tell user the log path
7. `eval_infer_batch.py` works in v1.2 (wespeaker installed); batch VCTK jobs still prefer `scripts/vctk_gsr_batch_infer.py`

## Pitfalls

- **Paths**: Use absolute paths for `--data_root` / `--gt_dir`; use project-relative paths for ckpts and outputs (with `-w "$PWD"`).
- **Permissions**: Omitting `-u` causes root-owned files on shared storage.
- **Pipe + tail**: `docker run ... 2>&1 | tail -30` hides progress until the container exits — avoid for long jobs; use log files instead.
- **Whisper FP16**: Already patched in the image (`docker/Dockerfile`); see `src/sense/infer/REAMD.md` if LayerNorm errors appear on a different image.
