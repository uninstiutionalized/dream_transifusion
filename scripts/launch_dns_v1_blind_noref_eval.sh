#!/usr/bin/env bash
# Non-reference metrics (DNSMOS + UTMOS) for DNS V1 blind enhanced outputs.
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
AUDIO_DIR="${1:-${PROJECT}/outputs/dns_v1_blind}"
DNSMOS_PATH="/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/DNSMOS/DNSMOS"
LOGDIR="${PROJECT}/logs/dns_v1_blind_noref_eval_$(date +%Y%m%d_%H%M%S)"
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
DNSMOS_PATH=\"$DNSMOS_PATH\"

echo '===== DNSMOS ====='
python src/sense/eval/eval_dnsmos.py \
  -t \"\$AUDIO_DIR\" \
  -d \"\$DNSMOS_PATH\" \
  -o \"\$AUDIO_DIR/_dnsmos.csv\"
python3 -c \"import json; d=json.load(open('\"\$AUDIO_DIR\"/_dnsmos.json')); print('DNSMOS', d)\"

echo '===== UTMOS ====='
python src/sense/eval/eval_utmos.py \
  --audio_dir \"\$AUDIO_DIR\" \
  --ext wav

echo '===== ALL NOREF EVAL DONE ====='
" > "${LOGDIR}/eval.log" 2>&1 &

cat > "${LOGDIR}/README.txt" <<EOF
DNS V1 blind non-ref eval launched at $(date)
Audio dir: ${AUDIO_DIR}
Metrics: DNSMOS (SIG/BAK/OVRL/P808) + UTMOS
Log: ${LOGDIR}/eval.log
EOF

echo "[launch] DNS blind noref eval pid=$! log=${LOGDIR}/eval.log"
