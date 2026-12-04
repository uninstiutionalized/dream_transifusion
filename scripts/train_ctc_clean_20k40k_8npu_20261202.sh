#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
cd /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr

ctc_run_root="$PWD/runs/ctc_clean_latent_cfm_20k40k_8npu_20261202_tb100"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CFM_CPU_THREADS=4
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$ctc_run_root/logging_dependencies:$PWD:${PYTHONPATH:-}"
export VC_JOB_ID="${VC_JOB_ID:-${HOSTNAME%-master-0}}"

python - <<'PY'
import json, os, socket
import tensorboard, torch, torch_npu
from torch.utils.tensorboard import SummaryWriter
assert torch.npu.device_count() == 8, torch.npu.device_count()
print('CTC_CLEAN_PREFLIGHT ' + json.dumps(dict(
    hostname=socket.gethostname(), parent_job=os.environ['VC_JOB_ID'],
    npu_count=torch.npu.device_count(), tensorboard=tensorboard.__version__,
    ctc_condition='clean', cfm_condition='noisy_mel', frames_per_rank=76800,
    tensorboard_every=100, wandb_enabled=False)), flush=True)
PY

python scripts/train_transfusion_two_stage.py \
  --stage1-config configs/transfusion/ctc_clean_latent_cfm_20k40k_stage1.yaml \
  --stage2-config configs/transfusion/ctc_clean_latent_cfm_20k40k_stage2.yaml \
  --num-processes 8 --step-plan 20k_40k \
  --report-to none \
  --output-root "$ctc_run_root" \
  2>&1 | tee "$ctc_run_root/training.log"
