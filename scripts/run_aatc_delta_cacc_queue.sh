#!/usr/bin/env bash
# Sequential AATC delta CAcc jobs. Reuses clean LID+ASR caches. 4-GPU enhanced ASR.
# Intended to be launched with nohup so SSH disconnect does not kill it.
set -u
set -o pipefail
trap '' HUP

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
CLEAN=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/aatc_testset_v1_release/clean
OLD=$WORKDIR/runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/aatc2025_test/cfm_clean24k_ft_winner/eval/delta_cacc
IMG=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:espnet
GPU_CSV=${GPU_CSV:-0,1,2,4}
IFS=',' read -r -a GPUS <<<"$GPU_CSV"
N=${#GPUS[@]}

MASTER_LOG=${MASTER_LOG:-$WORKDIR/runs/_aatc_delta_cacc_queue.log}

jobs=(
  "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/AnyEnhance-v1/output/aatc_testset_v1_release|/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/AnyEnhance-v1/output/aatc_testset_v1_release/eval/delta_cacc"
  "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/RE-USE/outputs/aatc_testset_v1_release/wav|/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/RE-USE/outputs/aatc_testset_v1_release/eval/delta_cacc"
  "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/AnyEnhance-v1/output/aatc_testset_v1_release_official360M|/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/AnyEnhance-v1/output/aatc_testset_v1_release_official360M/eval/delta_cacc"
  "/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE/SenSE_LLM_Base_online_16k_stage1/pipeline_infer_150000step_chunked_cfm_pretrained/aatc_testset_v1/wav|/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE/SenSE_LLM_Base_online_16k_stage1/pipeline_infer_150000step_chunked_cfm_pretrained/aatc_testset_v1/eval/delta_cacc"
)

log() { echo "[$(date -Is)] $*" | tee -a "$MASTER_LOG"; }

asr_one() {
  local enh=$1 out=$2 job=$3 gpu=$4
  docker run --rm --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 \
    -w "$WORKDIR" "$IMG" \
    python -m evaluation.aatc_delta_cacc \
      --clean-dir "$CLEAN" \
      --enhanced-dir "$enh" \
      --output-dir "$out" \
      --device cuda \
      --phase asr-enhanced \
      --num-splits "$N" \
      --job "$job" \
      --resume
}

run_one() {
  local enh=$1
  local out=$2
  mkdir -p "$out"
  cp -a "$OLD"/utt2lang.json "$OLD"/transcripts.clean.*.jsonl "$out"/
  printf '%s\n' "reused clean LID+ASR from $OLD" > "$out/_reused_clean_from.txt"
  log "START enhanced=$enh out=$out gpus=${GPUS[*]}"
  echo "===== asr-enhanced START $(date -Is) =====" | tee "$out/_asr-enhanced.log"
  local pids=()
  local i=1
  local gpu
  for gpu in "${GPUS[@]}"; do
    asr_one "$enh" "$out" "$i" "$gpu" >"$out/_asr-enhanced.job${i}.gpu${gpu}.log" 2>&1 &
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
  echo "===== asr-enhanced END $(date -Is) fail=$fail =====" | tee -a "$out/_asr-enhanced.log"
  if [ "$fail" -ne 0 ]; then
    log "FAIL ASR enhanced=$enh"
    return 1
  fi
  docker run --rm -w "$WORKDIR" "$IMG" \
    python -m evaluation.aatc_delta_cacc \
      --clean-dir "$CLEAN" \
      --enhanced-dir "$enh" \
      --output-dir "$out" \
      --phase score \
      --resume | tee "$out/_score.log"
  log "DONE enhanced=$enh $(grep -E 'Delta CAcc=' "$out/_score.log" | tail -1)"
}

log "QUEUE START n=${#jobs[@]} gpus=${GPUS[*]}"
fail_all=0
for spec in "${jobs[@]}"; do
  enh=${spec%%|*}
  out=${spec##*|}
  if ! run_one "$enh" "$out"; then
    fail_all=1
    log "CONTINUE after failure: $enh"
  fi
done
log "QUEUE END fail=$fail_all"
exit "$fail_all"
