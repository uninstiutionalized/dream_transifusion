#!/usr/bin/env bash
# Oracle-token CFM: noisy mel + GT S3 tokens from clean/ (no LLM).
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
DATA_ROOT="/hpc_stor03/sjtu_home/yiwei.guo/datasets/VCTK-GSR-test"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.0"
OUTPUT_ROOT="${PROJECT}/outputs_oracle_gt_token"
LOGDIR="${PROJECT}/logs/vctk_gsr_oracle_$(date +%Y%m%d_%H%M%S)"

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
    python scripts/vctk_gsr_oracle_token_infer.py \
      --data_root "$DATA_ROOT" \
      --clean_dir clean \
      --output_root "$OUTPUT_ROOT" \
      --dist_types "${dist_types[@]}" \
      --fm_ckpt_file ckpts/SenSE_Base/SenSE_CFM.safetensors \
      --save_sample_rate 16000 \
      --nfestep 8 \
      --cfg_strength 0.5 \
      --swaysampling -1 \
      --seed 0 \
    > "$logfile" 2>&1 &

  echo "[launch] GPU ${gpu} pid=$! log=${logfile}"
}

run_worker 5 clip-0.1 clip-0.25 downsample-4k
run_worker 6 downsample-2k downsample-8k downsample-16k
run_worker 7 noise-demand noiseanddownsample2k reverb-44k reverb-gtu

cat > "${LOGDIR}/README.txt" <<EOF
VCTK-GSR oracle-token CFM inference launched at $(date)
Mode: noisy mel + GT S3 tokens from clean/ (LLM skipped)
Noisy: non-cropped downsample-* + clip/noise/reverb
Project: ${PROJECT}
Output: ${OUTPUT_ROOT}/<dist_type>/*.wav
Logs: ${LOGDIR}/gpu*.log
EOF

echo "[launch] all workers started. logs: ${LOGDIR}"
echo "[launch] outputs: ${OUTPUT_ROOT}/<dist_type>/"
