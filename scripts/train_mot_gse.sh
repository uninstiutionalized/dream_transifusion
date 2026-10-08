#!/usr/bin/env bash
# Two GPUs, batch 8 per GPU, no accumulation: global batch 16.
# Example: CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_mot_gse.sh --resume runs/<run>/latest.pt
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

MOT_PYTHON="${MOT_PYTHON:-/hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-train/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONNOUSERSITE=1

exec "$MOT_PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
    train.py --config configs/mot/train_qwen3_mot_gse_24k_stage1.yaml "$@"
