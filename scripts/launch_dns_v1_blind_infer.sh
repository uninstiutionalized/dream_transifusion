#!/usr/bin/env bash
# SenSE inference on DNS Challenge V1 blind test set (no clean reference).
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
BLIND_DIR="/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/V1_2020_testset/blind_test_set_audio"
OUTPUT_DIR="${PROJECT}/outputs/dns_v1_blind"
LOGDIR="${PROJECT}/logs/dns_v1_blind_infer_$(date +%Y%m%d_%H%M%S)"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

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
  --exp_name dns_v1_blind \
  --save_sample_rate 16000 \
  --testset custom \
  --test_dir \"$BLIND_DIR\" \
  --output_dir \"$OUTPUT_DIR\" \
  --nfestep 8 \
  --odemethod euler \
  --cfg_strength 0.5 \
  --swaysampling -1 \
  --no_ref_audio
" > "${LOGDIR}/infer.log" 2>&1 &

cat > "${LOGDIR}/README.txt" <<EOF
DNS V1 blind inference launched at $(date)
Input: ${BLIND_DIR} (600 wav: 150 noreverb + 150 reverb + 300 realrec)
Output: ${OUTPUT_DIR}
GPU: ${GPU}
Settings: no_ref_audio, nfe=8, cfg=0.5, sr=16k
Log: ${LOGDIR}/infer.log

Monitor:
  tail -f ${LOGDIR}/infer.log
EOF

echo "[launch] DNS blind infer pid=$! log=${LOGDIR}/infer.log"
