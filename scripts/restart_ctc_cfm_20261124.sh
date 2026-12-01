#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
cd /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CFM_CPU_THREADS=4
export PYTHONUNBUFFERED=1 WANDB_MODE=offline
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
restart_root=runs/ctc_latent_cfm_20k40k_restart_20261124
mkdir -p "$restart_root"
hostname
npu-smi info
# The 8-rank update/validation/checkpoint preflight already completed in
# job-179550809465591385284-chenguanyu. Do not repeat it or reuse its weights.
python scripts/train_transfusion_two_stage.py \
  --stage1-config configs/transfusion/ctc_latent_cfm_20k40k_stage1.yaml \
  --stage2-config configs/transfusion/ctc_latent_cfm_20k40k_stage2.yaml \
  --num-processes 8 --step-plan 20k_40k --output-root "$restart_root" --resume \
  2>&1 | tee "$restart_root/training.log"
