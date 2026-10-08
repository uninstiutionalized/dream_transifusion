#!/usr/bin/env bash
# DNS V1 blind: DNSMOS + SIM only (no UTMOS / intrusive metrics).
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
AUDIO_DIR="${1:-${PROJECT}/outputs/dns_v1_blind}"
DNSMOS_PATH="/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/DNSMOS/DNSMOS"
META="${PROJECT}/meta/dns_v1_blind/blind.meta.scp"
LOGDIR="${PROJECT}/logs/dns_v1_blind_eval_$(date +%Y%m%d_%H%M%S)"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
RUN_DNSMOS="${RUN_DNSMOS:-1}"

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
DNSMOS_PATH=\"$DNSMOS_PATH\"
META=\"$META\"
RUN_DNSMOS=$RUN_DNSMOS

if [ \"\$RUN_DNSMOS\" = 1 ]; then
  echo '===== DNSMOS ====='
  python src/sense/eval/eval_dnsmos.py \
    -t \"\$AUDIO_DIR\" \
    -d \"\$DNSMOS_PATH\" \
    -o \"\$AUDIO_DIR/_dnsmos.csv\"
fi

echo '===== SIM (enhanced vs blind noisy input) ====='
python src/sense/eval/eval_metrics.py \
  -e sim \
  -m \"\$META\" \
  -g \"\$AUDIO_DIR\" \
  -n 1

echo '===== ALL DONE ====='
" > "${LOGDIR}/eval.log" 2>&1 &

cat > "${LOGDIR}/README.txt" <<EOF
DNS V1 blind eval (DNSMOS + SIM) launched at $(date)
Audio: ${AUDIO_DIR}
Meta: ${META} (SIM ref = original blind/noisy wav)
RUN_DNSMOS=${RUN_DNSMOS}
GPU: ${GPU}
Log: ${LOGDIR}/eval.log
EOF

echo "[launch] DNS blind eval pid=$! log=${LOGDIR}/eval.log"
