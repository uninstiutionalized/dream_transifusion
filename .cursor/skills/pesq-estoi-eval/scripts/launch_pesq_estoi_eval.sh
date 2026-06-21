#!/usr/bin/env bash
# PESQ + ESTOI (intrusive) vs clean reference directory.
# Usage: launch_pesq_estoi_eval.sh <enhanced_dir> <clean_gt_dir>
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
ENH_DIR="${1:?usage: $0 <enhanced_dir> <clean_gt_dir>}"
CLEAN_DIR="${2:?usage: $0 <enhanced_dir> <clean_gt_dir>}"
LOGDIR="${PROJECT}/logs/pesq_estoi_eval_$(date +%Y%m%d_%H%M%S)"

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
python src/sense/eval/intrusive_se_metrics.py \
  --testset_dir \"$ENH_DIR\" \
  --gt_dir \"$CLEAN_DIR\" \
  --json_path \"$ENH_DIR/_intrusive.json\" \
  --csv_path \"$ENH_DIR/_intrusive.csv\"
cat \"$ENH_DIR/_intrusive.json\"
" | tee "${LOGDIR}/eval.log"

echo "[done] log=${LOGDIR}/eval.log"
