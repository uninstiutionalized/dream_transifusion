#!/usr/bin/env bash
# Run NISQA on an audio directory inside the SenSE docker image.
# Usage: launch_nisqa_eval.sh <audio_dir> [nisqa.tar|nisqa_mos_only.tar]
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
AUDIO_DIR="${1:?usage: $0 <audio_dir> [model_tar]}"
MODEL="${2:-nisqa.tar}"
LOGDIR="${PROJECT}/logs/nisqa_eval_$(date +%Y%m%d_%H%M%S)"

mkdir -p "$LOGDIR"

docker run --rm \
  -w "$PROJECT" \
  -v /hpc_stor03:/hpc_stor03 \
  -v /aistor:/aistor \
  -u "$(id -u):$(id -g)" \
  "$IMAGE" \
  bash -lc "
set -euo pipefail
bash src/sense/eval/eval_nisqa.sh \"$AUDIO_DIR\" \"$MODEL\"
" | tee "${LOGDIR}/eval.log"

cat > "${LOGDIR}/README.txt" <<EOF
NISQA eval at $(date)
Audio: ${AUDIO_DIR}
Model: ${MODEL}
Log: ${LOGDIR}/eval.log
EOF

echo "[done] log=${LOGDIR}/eval.log"
