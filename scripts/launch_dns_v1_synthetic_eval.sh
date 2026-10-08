#!/usr/bin/env bash
# DNS V1 synthetic: DNSMOS + SIM (enhanced vs clean GT).
# Usage: launch_dns_v1_synthetic_eval.sh <no_reverb|with_reverb>
set -euo pipefail

SUBSET="${1:?usage: $0 <no_reverb|with_reverb>}"
PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
AUDIO_DIR="${PROJECT}/outputs/dns_v1_${SUBSET}"
META="${PROJECT}/meta/dns_v1_synthetic/${SUBSET}.meta.scp"
DNSMOS_PATH="/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/DNSMOS/DNSMOS"
LOGDIR="${PROJECT}/logs/dns_v1_${SUBSET}_eval_$(date +%Y%m%d_%H%M%S)"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$LOGDIR"

nohup docker run --rm --gpus all \
  -w "$PROJECT" \
  -v /hpc_stor03:/hpc_stor03 \
  -v /aistor:/aistor \
  -u "$(id -u):$(id -g)" \
  -e CUDA_VISIBLE_DEVICES="$GPU" \
  -e HOME="/hpc_stor03/sjtu_home/yiwei.guo" \
  "$IMAGE" \
  bash -lc "
set -euo pipefail
export PYTHONPATH=src
export PYTHONNOUSERSITE=1
AUDIO_DIR=\"$AUDIO_DIR\"
META=\"$META\"
DNSMOS_PATH=\"$DNSMOS_PATH\"

echo '===== DNSMOS ====='
python src/sense/eval/eval_dnsmos.py \
  -t \"\$AUDIO_DIR\" \
  -d \"\$DNSMOS_PATH\" \
  -o \"\$AUDIO_DIR/_dnsmos.csv\"

echo '===== SIM (enhanced vs clean GT) ====='
python src/sense/eval/eval_metrics.py \
  -e sim \
  -m \"\$META\" \
  -g \"\$AUDIO_DIR\" \
  -n 1

echo '===== ALL DONE ====='
" > "${LOGDIR}/eval.log" 2>&1 &

echo "[launch] ${SUBSET} eval pid=$! log=${LOGDIR}/eval.log"
