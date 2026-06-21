#!/usr/bin/env bash
# Speaker similarity (WavLM+ECAPA cosine) for enhanced wavs vs reference in meta.scp.
# Usage: launch_speaker_sim_eval.sh <meta.scp> <enhanced_dir> [gpu_id]
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
META="${1:?usage: $0 <meta.scp> <enhanced_dir> [gpu]}"
ENH_DIR="${2:?usage: $0 <meta.scp> <enhanced_dir> [gpu]}"
GPU="${3:-${CUDA_VISIBLE_DEVICES:-0}}"
LOGDIR="${PROJECT}/logs/speaker_sim_eval_$(date +%Y%m%d_%H%M%S)"

mkdir -p "$LOGDIR"

docker run --rm --gpus all \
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
python src/sense/eval/eval_metrics.py -e sim -m \"$META\" -g \"$ENH_DIR\" -n 1
tail -3 \"$ENH_DIR/_sim_results.jsonl\"
" | tee "${LOGDIR}/eval.log"

echo "[done] log=${LOGDIR}/eval.log results=${ENH_DIR}/_sim_results.jsonl"
