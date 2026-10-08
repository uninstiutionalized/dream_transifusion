#!/usr/bin/env bash
# SenSE Base inference on URGENT2026 track1 nonblind (simulation_non_blind/noisy/0).
# Only GPU2 currently has enough free memory on this machine.
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
NOISY_DIR="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/noisy/0"
OUTPUT_DIR="${PROJECT}/outputs/urgent2026_nonblind"
LOGDIR="${PROJECT}/logs/urgent2026_nonblind_infer_$(date +%Y%m%d_%H%M%S)"
GPU="${CUDA_VISIBLE_DEVICES:-2}"

mkdir -p "$LOGDIR" "$OUTPUT_DIR"

nohup docker run --rm --gpus all \
  -w "$PROJECT" \
  -v /hpc_stor03:/hpc_stor03 \
  -v /aistor:/aistor \
  -u "$(id -u):$(id -g)" \
  -e CUDA_VISIBLE_DEVICES="$GPU" \
  -e HF_ENDPOINT=https://hf-mirror.com \
  "$IMAGE" \
  bash -lc "
set -euo pipefail
export PYTHONPATH=src
export PYTHONNOUSERSITE=1
accelerate launch --num_processes 1 src/sense/eval/eval_infer_batch.py \
  --seed 0 \
  --llm_model SenSE_LLM_Base \
  --llm_ckpt_file ckpts/SenSE_Base/SenSE_LLM.safetensors \
  --fm_model SenSE_CFM_Base \
  --fm_ckpt_file ckpts/SenSE_Base/SenSE_CFM.safetensors \
  --exp_name urgent2026_nonblind \
  --save_sample_rate 24000 \
  --testset custom \
  --test_dir \"$NOISY_DIR\" \
  --output_dir \"$OUTPUT_DIR\" \
  --nfestep 8 \
  --odemethod euler \
  --cfg_strength 0.5 \
  --swaysampling -1 \
  --no_ref_audio
" > "${LOGDIR}/gpu${GPU}.log" 2>&1 &

cat > "${LOGDIR}/README.txt" <<EOF
URGENT2026 nonblind inference launched at $(date)
Input: ${NOISY_DIR} (1023 flac)
Output: ${OUTPUT_DIR}
GPU: ${GPU}
Settings: SenSE Base, no_ref_audio, nfe=8, cfg=0.5, sr=24k (native)
Log: ${LOGDIR}/gpu${GPU}.log

Monitor:
  tail -f ${LOGDIR}/gpu${GPU}.log
  ls ${OUTPUT_DIR}/*.wav 2>/dev/null | wc -l
EOF

echo "[launch] pid=$! log=${LOGDIR}/gpu${GPU}.log"
echo "[launch] logdir=${LOGDIR}"
