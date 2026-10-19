#!/usr/bin/env bash
# Invoke inside one VC task; all ranks use its allocated logical NPUs.
# Pass --step-plan 20k_40k or --step-plan 30k_60k; the training module
# prompts only on an interactive terminal and rejects an omitted plan in VC.
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
CFM_RUN_DIR="$(realpath "$1")"
shift
cd "$CFM_RUN_DIR/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export CFM_CPU_THREADS=4 PYTHONUNBUFFERED=1 WANDB_MODE=offline
python -m pip install -q tensorboard wandb
CFM_WORLD="$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["world_size"])' "$CFM_RUN_DIR/config.yaml")"
(
  while true; do
    date --iso-8601=seconds
    npu-smi info
    sleep 30
  done
) > "$CFM_RUN_DIR/npu_smi_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
CFM_MONITOR_PID=$!
trap 'kill "$CFM_MONITOR_PID" 2>/dev/null || true' EXIT
if [[ "$CFM_WORLD" == 1 ]]; then
  python -m enhance_cfm.train --config "$CFM_RUN_DIR/config.yaml" --output "$CFM_RUN_DIR" "$@" 2>&1 | tee -a "$CFM_RUN_DIR/train.log"
else
  accelerate launch --multi_gpu --num_machines 1 --num_processes "$CFM_WORLD" \
    --mixed_precision bf16 --num_cpu_threads_per_process 4 --main_process_port "${CFM_PORT:-29661}" \
    -m enhance_cfm.train --config "$CFM_RUN_DIR/config.yaml" --output "$CFM_RUN_DIR" "$@" 2>&1 | tee -a "$CFM_RUN_DIR/train.log"
fi
