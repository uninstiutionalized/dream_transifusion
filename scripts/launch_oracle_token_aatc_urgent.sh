#!/usr/bin/env bash
# Oracle-token CFM on AATC (GPU6) + URGENT2026 simulation_non_blind (GPU7).
# Survives SSH disconnect via nohup.
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
LOGDIR="${PROJECT}/logs/oracle_token_aatc_urgent_$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="${PROJECT}/outputs_oracle_gt_token"

AATC_NOISY="/hpc_stor03/sjtu_home/yiwei.guo/datasets/aatc_testset_v1_release/noisy"
AATC_CLEAN="/hpc_stor03/sjtu_home/yiwei.guo/datasets/aatc_testset_v1_release/clean"
AATC_OUT="${OUTPUT_ROOT}/aatc_testset_v1"

URGENT_NOISY="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/noisy"
URGENT_CLEAN="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean"
URGENT_OUT="${OUTPUT_ROOT}/urgent2026_simulation_non_blind"

mkdir -p "$LOGDIR" "$AATC_OUT" "$URGENT_OUT"

run_one() {
  local gpu="$1"
  local noisy_dir="$2"
  local clean_dir="$3"
  local output_dir="$4"
  local tag="$5"
  local logfile="${LOGDIR}/${tag}_gpu${gpu}.log"

  echo "[launch] ${tag} GPU${gpu} -> ${output_dir}"
  nohup docker run --gpus all --rm \
    -w "$PROJECT" \
    -v /hpc_stor03:/hpc_stor03 \
    -v /aistor:/aistor \
    -u "$(id -u):$(id -g)" \
    -e HF_ENDPOINT=https://hf-mirror.com \
    -e CUDA_VISIBLE_DEVICES="${gpu}" \
    -e PYTHONPATH=src \
    -e PYTHONNOUSERSITE=1 \
    "$IMAGE" \
    python scripts/oracle_token_infer.py \
      --noisy_dir "$noisy_dir" \
      --clean_dir "$clean_dir" \
      --output_dir "$output_dir" \
      --fm_ckpt_file ckpts/SenSE_Base/SenSE_CFM.safetensors \
      --nfestep 8 \
      --cfg_strength 0.5 \
      --swaysampling -1 \
      --seed 0 \
      --skip_existing \
    > "$logfile" 2>&1 &

  echo "[launch] ${tag} pid=$! log=${logfile}"
}

# GPU6: AATC (300 wav)
run_one 6 "$AATC_NOISY" "$AATC_CLEAN" "$AATC_OUT" "aatc"

# GPU7: URGENT (1023 flac)
run_one 7 "$URGENT_NOISY" "$URGENT_CLEAN" "$URGENT_OUT" "urgent"

cat > "${LOGDIR}/README.txt" <<EOF
Oracle-token CFM launched at $(date)
Mode: noisy mel + GT S3 tokens from clean (LLM skipped)
Save SR: vocoder native (24 kHz)
Image: ${IMAGE}
GPUs: 6=AATC, 7=URGENT

AATC:
  noisy: ${AATC_NOISY}
  clean: ${AATC_CLEAN}
  out:   ${AATC_OUT}

URGENT:
  noisy: ${URGENT_NOISY}
  clean: ${URGENT_CLEAN}
  out:   ${URGENT_OUT}

Monitor:
  tail -f ${LOGDIR}/aatc_gpu6.log
  tail -f ${LOGDIR}/urgent_gpu7.log
  find ${AATC_OUT} -name '*.wav' | wc -l
  find ${URGENT_OUT} -name '*.wav' | wc -l
EOF

echo "[launch] logdir=${LOGDIR}"
echo "[launch] outputs: ${AATC_OUT}  ${URGENT_OUT}"
