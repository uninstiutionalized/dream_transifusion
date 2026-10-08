#!/usr/bin/env bash
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
python -m pip install --disable-pip-version-check --target /tmp/cgy_debug_threads_deps 'tensorboard<2.20' 'numpy<2'
export PYTHONPATH=/tmp/cgy_debug_threads_deps:${PYTHONPATH:-}
for threads in 64 1 4 32; do
    export CFM_DEBUG_THREADS="$threads"
    export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" NUMEXPR_NUM_THREADS="$threads" VECLIB_NUM_THREADS="$threads"
    accelerate launch --num_processes 4 --num_cpu_threads_per_process "$threads" \
        scripts/train_sense_cfm_ascend.py \
        --config configs/sense_cfm_ascend/coldstart_cfm_20000_8npu.yaml \
        --data-config runs/sense_cfm_data_index/data_clean24k_indexed.yaml \
        --batch-size-per-device 16 --allow-world-size-mismatch --max-updates 20 \
        --output-dir "runs/debug_cfm_threads_20260920/t${threads}"
done
