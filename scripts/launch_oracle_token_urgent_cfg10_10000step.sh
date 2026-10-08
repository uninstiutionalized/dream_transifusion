#!/usr/bin/env bash
# Oracle-token CFM on URGENT2026 using cfg10 model_10000_infer.pt with CFG=0.5.
# 4-way shard on GPU 4/5/6/7.
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
LOGDIR="${PROJECT}/logs/oracle_token_urgent_cfg10_10000step_$(date +%Y%m%d_%H%M%S)"
CKPT="${PROJECT}/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft_cfg10/model_10000_infer.pt"
NOISY="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/noisy"
CLEAN="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean"
OUT="${PROJECT}/outputs_oracle_gt_token/SenSE_CFM_Base_clean24k_enhancement_ft_cfg_10000step"
CFG="${CFG:-0.5}"
NUM_SHARDS=4

mkdir -p "$LOGDIR" "$OUT"

run_shard() {
  local gpu="$1"
  local shard_id="$2"
  local logfile="${LOGDIR}/shard${shard_id}_gpu${gpu}.log"

  echo "[launch] shard=${shard_id}/${NUM_SHARDS} cfg=${CFG} GPU${gpu} -> ${OUT}"
  nohup docker run --gpus all --rm \
    -w "$PROJECT" \
    -v /hpc_stor03:/hpc_stor03 \
    -v /aistor:/aistor \
    -u "$(id -u):$(id -g)" \
    -e HF_ENDPOINT=https://hf-mirror.com \
    -e CUDA_VISIBLE_DEVICES="${gpu}" \
    -e PYTHONPATH=src \
    -e PYTHONNOUSERSITE=1 \
    -e NUMBA_CACHE_DIR="/tmp/numba_cache_gpu${gpu}_cfg10_10000_s${shard_id}" \
    "$IMAGE" \
    python scripts/oracle_token_infer.py \
      --noisy_dir "$NOISY" \
      --clean_dir "$CLEAN" \
      --output_dir "$OUT" \
      --fm_model SenSE_CFM_Base \
      --fm_ckpt_file "$CKPT" \
      --nfestep 8 \
      --cfg_strength "$CFG" \
      --swaysampling -1 \
      --seed 0 \
      --shard_id "$shard_id" \
      --num_shards "$NUM_SHARDS" \
      --skip_existing \
    > "$logfile" 2>&1 &
  echo "[launch] shard${shard_id} pid=$! log=${logfile}"
}

run_shard 4 0
run_shard 5 1
run_shard 6 2
run_shard 7 3

cat > "${LOGDIR}/README.txt" <<EOF
Oracle-token CFM launched at $(date)
Ckpt: model_10000.pt -> model_10000_infer.pt
CFG: cfg_strength=${CFG}
Output: ${OUT}
Dataset: URGENT2026 simulation_non_blind (1023 files, 4 shards)
GPU4: shard 0/4
GPU5: shard 1/4
GPU6: shard 2/4
GPU7: shard 3/4
EOF

echo "[launch] logdir=${LOGDIR}"
