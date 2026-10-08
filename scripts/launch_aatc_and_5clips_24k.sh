#!/usr/bin/env bash
# Regenerate URGENT2026 5-clip demo + AATC (300) at native 24 kHz on one GPU.
# Usage: CUDA_VISIBLE_DEVICES=3 bash scripts/launch_aatc_and_5clips_24k.sh
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
GPU="${CUDA_VISIBLE_DEVICES:-3}"
LOGDIR="${PROJECT}/logs/aatc_and_5clips_24k_$(date +%Y%m%d_%H%M%S)"

mkdir -p "$LOGDIR" \
  "${PROJECT}/outputs/urgent2026_5clips" \
  "${PROJECT}/outputs/aatc_testset_v1"

run_infer() {
  local test_dir="$1"
  local output_dir="$2"
  local exp_name="$3"
  local logfile="$4"

  docker run --rm --gpus all \
    -w "$PROJECT" \
    -v /hpc_stor03:/hpc_stor03 \
    -v /aistor:/aistor \
    -u "$(id -u):$(id -g)" \
    -e CUDA_VISIBLE_DEVICES="$GPU" \
    -e HF_ENDPOINT=https://hf-mirror.com \
    "$IMAGE" \
    bash -lc "
set -euo pipefail
export PYTHONPATH=src PYTHONNOUSERSITE=1
accelerate launch --num_processes 1 src/sense/eval/eval_infer_batch.py \
  --seed 0 \
  --llm_model SenSE_LLM_Base \
  --llm_ckpt_file ckpts/SenSE_Base/SenSE_LLM.safetensors \
  --fm_model SenSE_CFM_Base \
  --fm_ckpt_file ckpts/SenSE_Base/SenSE_CFM.safetensors \
  --exp_name ${exp_name} \
  --save_sample_rate 24000 \
  --testset custom \
  --test_dir ${test_dir} \
  --output_dir ${output_dir} \
  --nfestep 8 \
  --odemethod euler \
  --cfg_strength 0.5 \
  --swaysampling -1 \
  --no_ref_audio
" > "$logfile" 2>&1
}

{
  echo "[$(date)] GPU=${GPU} start"
  echo "[$(date)] [1/2] urgent2026 5clips @24k"
  run_infer \
    "${PROJECT}/meta/urgent2026_5clips/shard" \
    "${PROJECT}/outputs/urgent2026_5clips" \
    urgent2026_5clips_24k \
    "${LOGDIR}/5clips.log"
  echo "[$(date)] [1/2] done  n=$(ls "${PROJECT}/outputs/urgent2026_5clips"/*.wav 2>/dev/null | wc -l)"

  echo "[$(date)] [2/2] aatc 300 @24k"
  run_infer \
    /hpc_stor03/sjtu_home/yiwei.guo/datasets/aatc_testset_v1_release/noisy \
    "${PROJECT}/outputs/aatc_testset_v1" \
    aatc_testset_v1_24k \
    "${LOGDIR}/aatc.log"
  echo "[$(date)] [2/2] done  n=$(ls "${PROJECT}/outputs/aatc_testset_v1"/*.wav 2>/dev/null | wc -l)"
  echo "[$(date)] all done"
} > "${LOGDIR}/master.log" 2>&1 &

cat > "${LOGDIR}/README.txt" <<EOF
24 kHz regen launched at $(date)
GPU: ${GPU}
1) outputs/urgent2026_5clips
2) outputs/aatc_testset_v1
Logdir: ${LOGDIR}
EOF

echo "[launch] pid=$! logdir=${LOGDIR}"
