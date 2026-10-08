#!/usr/bin/env bash
# Run inside a single VC task, with all local NPUs assigned to that task.
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  set -u
fi
cd "$TASK_ROOT"
export PYTHONPATH="$TASK_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
CFM_PROCESSES="${CFM_PROCESSES:-8}"
if [[ "$CFM_PROCESSES" == 1 ]]; then
  exec python -u -m sense.train.train_cfm_paper "$@"
else
  exec accelerate launch --multi_gpu --num_machines 1 --num_processes "$CFM_PROCESSES" \
    --mixed_precision bf16 --num_cpu_threads_per_process "$OMP_NUM_THREADS" \
    --main_process_port "${CFM_PORT:-29641}" -m sense.train.train_cfm_paper "$@"
fi
