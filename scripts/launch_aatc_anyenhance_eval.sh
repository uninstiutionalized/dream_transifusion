#!/usr/bin/env bash
# Eval AnyEnhance outputs on AATC testset v1: PESQ/ESTOI, DNSMOS, SIM (vs clean).
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
ENH_DIR="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/AnyEnhance-v1/output/aatc_testset_v1_release"
CLEAN_DIR="/hpc_stor03/sjtu_home/yiwei.guo/datasets/aatc_testset_v1_release/clean"
META="${PROJECT}/meta/aatc_testset_v1/anyenhance.meta.scp"
DNSMOS_PATH="/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/DNSMOS/DNSMOS"
LOGDIR="${PROJECT}/logs/aatc_anyenhance_eval_$(date +%Y%m%d_%H%M%S)"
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
ENH_DIR=\"$ENH_DIR\"
CLEAN_DIR=\"$CLEAN_DIR\"
META=\"$META\"
DNSMOS_PATH=\"$DNSMOS_PATH\"

echo '===== PESQ / ESTOI ====='
python src/sense/eval/intrusive_se_metrics.py \
  --testset_dir \"\$ENH_DIR\" \
  --gt_dir \"\$CLEAN_DIR\" \
  --json_path \"\$ENH_DIR/_intrusive.json\" \
  --csv_path \"\$ENH_DIR/_intrusive.csv\"

echo '===== DNSMOS ====='
python src/sense/eval/eval_dnsmos.py \
  -t \"\$ENH_DIR\" \
  -d \"\$DNSMOS_PATH\" \
  -o \"\$ENH_DIR/_dnsmos.csv\"

echo '===== SIM (enhanced vs clean) ====='
python src/sense/eval/eval_metrics.py \
  -e sim \
  -m \"\$META\" \
  -g \"\$ENH_DIR\" \
  -n 1

echo '===== ALL DONE ====='
" > "${LOGDIR}/eval.log" 2>&1 &

cat > "${LOGDIR}/README.txt" <<EOF
AATC AnyEnhance eval launched at $(date)
Enhanced: ${ENH_DIR}
Clean GT: ${CLEAN_DIR}
Metrics: PESQ, ESTOI, DNSMOS, SIM
GPU (SIM): ${GPU}
Log: ${LOGDIR}/eval.log
EOF

echo "[launch] aatc anyenhance eval pid=$! log=${LOGDIR}/eval.log"
