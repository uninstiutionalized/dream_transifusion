#!/usr/bin/env bash
# Background PESQ/ESTOI eval: clean/ as GT, all 10 distortion types, both output roots.
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
GT="/hpc_stor03/sjtu_home/yiwei.guo/datasets/VCTK-GSR-test/clean"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.0"
LOGDIR="${PROJECT}/logs/vctk_gsr_eval_$(date +%Y%m%d_%H%M%S)"

mkdir -p "$LOGDIR"

DIST_TYPES=(
  clip-0.1 clip-0.25
  downsample-2k downsample-4k downsample-8k downsample-16k
  noise-demand noiseanddownsample2k reverb-44k reverb-gtu
)

nohup docker run --rm \
  -w "$PROJECT" \
  -v /hpc_stor03:/hpc_stor03 \
  -v /aistor:/aistor \
  -u "$(id -u):$(id -g)" \
  "$IMAGE" \
  bash -lc "
set -euo pipefail
GT=\"$GT\"
for root in outputs outputs_oracle_gt_token; do
  for dist in ${DIST_TYPES[*]}; do
    echo \"===== \$root / \$dist =====\"
    python src/sense/eval/intrusive_se_metrics.py \
      --testset_dir \"\$root/\$dist\" \
      --gt_dir \"\$GT\" \
      --json_path \"\$root/\$dist/_intrusive.json\" \
      --csv_path \"\$root/\$dist/_intrusive.csv\"
  done
done
echo \"===== ALL DONE =====\"
" > "${LOGDIR}/eval.log" 2>&1 &

cat > "${LOGDIR}/README.txt" <<EOF
VCTK-GSR intrusive eval (PESQ/ESTOI) launched at $(date)
GT: ${GT}
Outputs: outputs/ + outputs_oracle_gt_token/ (10 dist types each)
Log: ${LOGDIR}/eval.log

Monitor:
  tail -f ${LOGDIR}/eval.log
EOF

echo "[launch] eval pid=$! log=${LOGDIR}/eval.log"
