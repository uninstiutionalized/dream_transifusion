#!/usr/bin/env bash
# SIM eval (speaker similarity vs clean GT) for VCTK-GSR enhanced outputs.
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
META_DIR="${PROJECT}/meta/vctk_gsr_eval"
LOGDIR="${PROJECT}/logs/vctk_gsr_sim_eval_$(date +%Y%m%d_%H%M%S)"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

# Usage: ./launch_vctk_gsr_sim_eval.sh [output_root]
OUTPUT_ROOT="${1:-outputs_oracle_gt_token}"

mkdir -p "$LOGDIR"

DIST_TYPES=(
  clip-0.1 clip-0.25
  downsample-2k downsample-4k downsample-8k downsample-16k
  noise-demand noiseanddownsample2k reverb-44k reverb-gtu
)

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
ROOT=\"$OUTPUT_ROOT\"
META_DIR=\"$META_DIR\"
for dist in ${DIST_TYPES[*]}; do
  echo \"===== SIM \$ROOT / \$dist =====\"
  python src/sense/eval/eval_metrics.py \
    -e sim \
    -m \"\$META_DIR/\$dist.meta.scp\" \
    -g \"\$ROOT/\$dist\" \
    -n 1
done
echo \"===== ALL SIM DONE =====\"
" > "${LOGDIR}/eval.log" 2>&1 &

cat > "${LOGDIR}/README.txt" <<EOF
VCTK-GSR SIM eval launched at $(date)
Output root: ${OUTPUT_ROOT}
Meta: ${META_DIR}
GPU: ${GPU}
Log: ${LOGDIR}/eval.log

Monitor:
  tail -f ${LOGDIR}/eval.log
EOF

echo "[launch] SIM eval pid=$! log=${LOGDIR}/eval.log"
