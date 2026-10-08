#!/usr/bin/env bash
# Oracle-token CFM on URGENT2026 using cfg10 model_last_infer.pt with CFG=0.5.
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
LOGDIR="${PROJECT}/logs/oracle_token_urgent_cfg10_model_last_$(date +%Y%m%d_%H%M%S)"
CKPT="${PROJECT}/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft_cfg10/model_last_infer.pt"
NOISY="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/noisy"
CLEAN="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean"
OUT="${PROJECT}/outputs_oracle_gt_token/SenSE_CFM_Base_clean24k_enhancement_ft_cfg_model_last"
GPU="${GPU:-4}"
CFG="${CFG:-0.5}"

mkdir -p "$LOGDIR" "$OUT"
logfile="${LOGDIR}/cfg_gpu${GPU}.log"

echo "[launch] cfg=${CFG} GPU${GPU} ckpt=${CKPT} -> ${OUT}"
nohup docker run --gpus all --rm \
  -w "$PROJECT" \
  -v /hpc_stor03:/hpc_stor03 \
  -v /aistor:/aistor \
  -u "$(id -u):$(id -g)" \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e CUDA_VISIBLE_DEVICES="${GPU}" \
  -e PYTHONPATH=src \
  -e PYTHONNOUSERSITE=1 \
  -e NUMBA_CACHE_DIR="/tmp/numba_cache_gpu${GPU}_cfg10" \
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
    --skip_existing \
  > "$logfile" 2>&1 &

echo "[launch] pid=$! log=${logfile}"
cat > "${LOGDIR}/README.txt" <<EOF
Oracle-token CFM launched at $(date)
Ckpt source: model_last.pt -> model_last_infer.pt
GPU${GPU}: cfg_strength=${CFG} -> ${OUT}
Dataset: URGENT2026 simulation_non_blind
EOF
echo "[launch] logdir=${LOGDIR}"
