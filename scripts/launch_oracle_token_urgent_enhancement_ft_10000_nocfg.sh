#!/usr/bin/env bash
# Oracle-token CFM on URGENT2026 simulation_non_blind using model_10000.pt.
# GPUs 4 and 5, two shards, native 24 kHz, CFG disabled.
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
LOGDIR="${PROJECT}/logs/oracle_token_urgent_enhancement_ft_10000_nocfg_$(date +%Y%m%d_%H%M%S)"
OUT="${PROJECT}/outputs_oracle_gt_token/SenSE_CFM_Base_clean24k_enhancement_ft_10000step_nocfg"
CKPT="${PROJECT}/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_10000.pt"
NOISY="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/noisy"
CLEAN="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean"
GPUS=(4 5)
NUM_SHARDS=${#GPUS[@]}

mkdir -p "$LOGDIR" "$OUT"

for i in "${!GPUS[@]}"; do
  gpu="${GPUS[$i]}"
  logfile="${LOGDIR}/gpu${gpu}_shard${i}.log"
  echo "[launch] GPU${gpu} shard ${i}/${NUM_SHARDS} -> ${OUT}"
  nohup docker run --gpus all --rm \
    -w "$PROJECT" \
    -v /hpc_stor03:/hpc_stor03 \
    -v /aistor:/aistor \
    -u "$(id -u):$(id -g)" \
    -e HF_ENDPOINT=https://hf-mirror.com \
    -e CUDA_VISIBLE_DEVICES="${gpu}" \
    -e PYTHONPATH=src \
    -e PYTHONNOUSERSITE=1 \
    -e NUMBA_CACHE_DIR="/tmp/numba_cache_gpu${gpu}" \
    "$IMAGE" \
    python scripts/oracle_token_infer.py \
      --noisy_dir "$NOISY" \
      --clean_dir "$CLEAN" \
      --output_dir "$OUT" \
      --fm_model SenSE_CFM_Base \
      --fm_ckpt_file "$CKPT" \
      --nfestep 8 \
      --cfg_strength 0.0 \
      --swaysampling -1 \
      --seed 0 \
      --skip_existing \
      --shard_id "$i" \
      --num_shards "$NUM_SHARDS" \
    > "$logfile" 2>&1 &
  echo "[launch] GPU${gpu} pid=$! log=${logfile}"
done

cat > "${LOGDIR}/README.txt" <<EOF
Oracle-token CFM launched at $(date)
Mode: noisy mel + GT S3 tokens from clean (LLM skipped)
CFG: disabled (cfg_strength=0.0)
Ckpt: ${CKPT}
Save SR: vocoder native 24 kHz
GPUs: 4=shard0, 5=shard1
Out: ${OUT}
EOF

echo "[launch] logdir=${LOGDIR}"
echo "[launch] output=${OUT}"
