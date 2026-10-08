#!/usr/bin/env bash
# Run AATC delta CAcc: LID (already done or --lid), then 4-GPU ASR, then score.
set -u
set -o pipefail

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
CLEAN=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/aatc_testset_v1_release/clean
ENH=${1:?enhanced wav dir}
OUT=${2:?output dir}
GPU_CSV=${3:-0,1,2,4}
IMG=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:espnet

mkdir -p "$OUT"
IFS=',' read -r -a GPUS <<<"$GPU_CSV"
N=${#GPUS[@]}

asr_one() {
  local phase=$1
  local job=$2
  local gpu=$3
  docker run --rm --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 \
    -w "$WORKDIR" "$IMG" \
    python -m evaluation.aatc_delta_cacc \
      --clean-dir "$CLEAN" \
      --enhanced-dir "$ENH" \
      --output-dir "$OUT" \
      --device cuda \
      --phase "$phase" \
      --num-splits "$N" \
      --job "$job" \
      --resume
}

run_phase() {
  local phase=$1
  echo "===== $phase START $(date -Is) gpus=${GPUS[*]} =====" | tee "$OUT/_${phase}.log"
  local pids=()
  local i=1
  local gpu
  for gpu in "${GPUS[@]}"; do
    asr_one "$phase" "$i" "$gpu" >"$OUT/_${phase}.job${i}.gpu${gpu}.log" 2>&1 &
    pids+=($!)
    i=$((i + 1))
  done
  local fail=0
  local pid
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done
  echo "===== $phase END $(date -Is) fail=$fail =====" | tee -a "$OUT/_${phase}.log"
  return "$fail"
}

run_phase asr-clean
run_phase asr-enhanced

docker run --rm -w "$WORKDIR" "$IMG" \
  python -m evaluation.aatc_delta_cacc \
    --clean-dir "$CLEAN" \
    --enhanced-dir "$ENH" \
    --output-dir "$OUT" \
    --phase score \
    --resume | tee "$OUT/_score.log"
