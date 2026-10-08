#!/usr/bin/env bash
# Oracle-token CFM on URGENT2026 using model_last_infer.pt (frozen from model_last.pt).
# GPU4 = no CFG, GPU5 = default CFG (0.5), both full dataset in parallel.
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
LOGDIR="${PROJECT}/logs/oracle_token_urgent_model_last_$(date +%Y%m%d_%H%M%S)"
CKPT="${PROJECT}/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_infer.pt"
NOISY="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/noisy"
CLEAN="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean"
OUT_NOCFG="${PROJECT}/outputs_oracle_gt_token/SenSE_CFM_Base_clean24k_enhancement_ft_model_last_nocfg"
OUT_CFG="${PROJECT}/outputs_oracle_gt_token/SenSE_CFM_Base_clean24k_enhancement_ft_model_last"

mkdir -p "$LOGDIR" "$OUT_NOCFG" "$OUT_CFG"

run_one() {
  local gpu="$1"
  local cfg="$2"
  local out="$3"
  local tag="$4"
  local logfile="${LOGDIR}/${tag}_gpu${gpu}.log"

  echo "[launch] ${tag} GPU${gpu} cfg=${cfg} -> ${out}"
  nohup docker run --gpus all --rm \
    -w "$PROJECT" \
    -v /hpc_stor03:/hpc_stor03 \
    -v /aistor:/aistor \
    -u "$(id -u):$(id -g)" \
    -e HF_ENDPOINT=https://hf-mirror.com \
    -e CUDA_VISIBLE_DEVICES="${gpu}" \
    -e PYTHONPATH=src \
    -e PYTHONNOUSERSITE=1 \
    -e NUMBA_CACHE_DIR="/tmp/numba_cache_gpu${gpu}_${tag}" \
    "$IMAGE" \
    python scripts/oracle_token_infer.py \
      --noisy_dir "$NOISY" \
      --clean_dir "$CLEAN" \
      --output_dir "$out" \
      --fm_model SenSE_CFM_Base \
      --fm_ckpt_file "$CKPT" \
      --nfestep 8 \
      --cfg_strength "$cfg" \
      --swaysampling -1 \
      --seed 0 \
      --skip_existing \
    > "$logfile" 2>&1 &
  echo "[launch] ${tag} pid=$! log=${logfile}"
}

run_one 4 0.0 "$OUT_NOCFG" "nocfg"
run_one 5 0.5 "$OUT_CFG" "cfg"

cat > "${LOGDIR}/README.txt" <<EOF
Oracle-token CFM launched at $(date)
Ckpt source: model_last.pt -> model_last_infer.pt
GPU4: nocfg (cfg_strength=0.0) -> ${OUT_NOCFG}
GPU5: cfg (cfg_strength=0.5) -> ${OUT_CFG}
Dataset: URGENT2026 simulation_non_blind
EOF

echo "[launch] logdir=${LOGDIR}"
