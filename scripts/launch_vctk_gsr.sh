#!/usr/bin/env bash
# Launch VCTK-GSR full inference (LLM + CFM) on 3 GPUs.
# Data convention: noisy from dataset folders; GT for eval is datasets/.../clean/
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
DATA_ROOT="/hpc_stor03/sjtu_home/yiwei.guo/datasets/VCTK-GSR-test"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.0"
OUTPUT_ROOT="${PROJECT}/outputs"
LOGDIR="${PROJECT}/logs/vctk_gsr_$(date +%Y%m%d_%H%M%S)"

mkdir -p "$LOGDIR" "$OUTPUT_ROOT"

run_worker() {
  local gpu="$1"
  shift
  local -a dist_types=("$@")
  local logfile="${LOGDIR}/gpu${gpu}.log"

  echo "[launch] GPU ${gpu} -> ${dist_types[*]}"
  nohup docker run --gpus all --rm \
    -w "$PROJECT" \
    -v /hpc_stor03:/hpc_stor03 \
    -v /aistor:/aistor \
    -u "$(id -u):$(id -g)" \
    -e HF_ENDPOINT=https://hf-mirror.com \
    -e CUDA_VISIBLE_DEVICES="${gpu}" \
    "$IMAGE" \
    python scripts/vctk_gsr_batch_infer.py \
      --data_root "$DATA_ROOT" \
      --output_root "$OUTPUT_ROOT" \
      --dist_types "${dist_types[@]}" \
      --llm_ckpt_file ckpts/SenSE_Base/SenSE_LLM.safetensors \
      --fm_ckpt_file ckpts/SenSE_Base/SenSE_CFM.safetensors \
      --save_sample_rate 16000 \
      --nfestep 8 \
      --cfg_strength 0.5 \
      --swaysampling -1 \
      --seed 0 \
    > "$logfile" 2>&1 &

  echo "[launch] GPU ${gpu} pid=$! log=${logfile}"
}

# clean-aligned: non-cropped downsample folders
run_worker 5 clip-0.1 clip-0.25 downsample-4k
run_worker 6 downsample-2k downsample-8k downsample-16k
run_worker 7 noise-demand noiseanddownsample2k reverb-44k reverb-gtu

cat > "${LOGDIR}/README.txt" <<EOF
VCTK-GSR LLM+CFM inference launched at $(date)
GT reference for eval: ${DATA_ROOT}/clean/
Noisy: non-cropped downsample-* + clip/noise/reverb
Project: ${PROJECT}
Output: ${OUTPUT_ROOT}/<dist_type>/*.wav
Logs: ${LOGDIR}/gpu*.log
EOF

echo "[launch] all workers started. logs: ${LOGDIR}"
echo "[launch] outputs: ${OUTPUT_ROOT}/<dist_type>/"
