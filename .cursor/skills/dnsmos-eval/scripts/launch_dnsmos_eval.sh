#!/usr/bin/env bash
# DNSMOS non-reference eval on a directory of wav files.
# Usage: launch_dnsmos_eval.sh <audio_dir>
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
AUDIO_DIR="${1:?usage: $0 <audio_dir>}"
DNSMOS_PATH="/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/DNSMOS/DNSMOS"
LOGDIR="${PROJECT}/logs/dnsmos_eval_$(date +%Y%m%d_%H%M%S)"

mkdir -p "$LOGDIR"

docker run --rm \
  -w "$PROJECT" \
  -v /hpc_stor03:/hpc_stor03 \
  -v /aistor:/aistor \
  -u "$(id -u):$(id -g)" \
  "$IMAGE" \
  bash -lc "
set -euo pipefail
export PYTHONPATH=src
export PYTHONNOUSERSITE=1
python src/sense/eval/eval_dnsmos.py \
  -t \"$AUDIO_DIR\" \
  -d \"$DNSMOS_PATH\" \
  -o \"$AUDIO_DIR/_dnsmos.csv\"
cat \"$AUDIO_DIR/_dnsmos.json\"
" | tee "${LOGDIR}/eval.log"

echo "[done] log=${LOGDIR}/eval.log"
