#!/usr/bin/env bash
# Parallel full DNSMOS eval for VCTK-GSR enhanced outputs (CPU, no GPU).
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
DNSMOS_PATH="/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/DNSMOS/DNSMOS"
LOGDIR="${PROJECT}/logs/vctk_gsr_dnsmos_eval_$(date +%Y%m%d_%H%M%S)"
MAX_PARALLEL="${MAX_PARALLEL:-8}"

DIST_TYPES=(
  clip-0.1 clip-0.25
  downsample-2k downsample-4k downsample-8k downsample-16k
  noise-demand noiseanddownsample2k reverb-44k reverb-gtu
)

mkdir -p "$LOGDIR"

nohup docker run --rm \
  -w "$PROJECT" \
  -v /hpc_stor03:/hpc_stor03 \
  -v /aistor:/aistor \
  -u "$(id -u):$(id -g)" \
  "$IMAGE" \
  bash -lc "
set -euo pipefail
export PYTHONPATH=src
export PYTHONNOUSERSITE=1
DNSMOS_PATH=\"$DNSMOS_PATH\"
MAX_PARALLEL=$MAX_PARALLEL

run_dnsmos() {
  local root=\"\$1\" dist=\"\$2\"
  local out_dir=\"\$root/\$dist\"
  local log=\"$LOGDIR/\${root//\//_}_\${dist}.log\"
  echo \"[start] \$root / \$dist\" >> \"$LOGDIR/eval.log\"
  python src/sense/eval/eval_dnsmos.py \
    -t \"\$out_dir\" \
    -d \"\$DNSMOS_PATH\" \
    -o \"\$out_dir/_dnsmos.csv\" \
    > \"\$log\" 2>&1
  echo \"[done] \$root / \$dist\" >> \"$LOGDIR/eval.log\"
}

for root in outputs outputs_oracle_gt_token; do
  for dist in ${DIST_TYPES[*]}; do
    while [ \"\$(jobs -rp | wc -l)\" -ge \"\$MAX_PARALLEL\" ]; do
      wait -n || true
    done
    run_dnsmos \"\$root\" \"\$dist\" &
  done
done
wait
echo \"===== ALL DNSMOS DONE =====\" >> \"$LOGDIR/eval.log\"
" > "${LOGDIR}/docker.log" 2>&1 &

cat > "${LOGDIR}/README.txt" <<EOF
VCTK-GSR DNSMOS eval launched at $(date)
DNSMOS models: ${DNSMOS_PATH}
Outputs: outputs/ + outputs_oracle_gt_token/ (10 dist types each)
Parallel jobs: ${MAX_PARALLEL}
Summary log: ${LOGDIR}/eval.log
Per-job logs: ${LOGDIR}/<root>_<dist>.log
Docker log: ${LOGDIR}/docker.log

Monitor:
  tail -f ${LOGDIR}/eval.log
EOF

echo "[launch] DNSMOS eval pid=$! logdir=${LOGDIR}"
