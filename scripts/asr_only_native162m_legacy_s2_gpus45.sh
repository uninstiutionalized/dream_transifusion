#!/usr/bin/env bash
# ASR/CAcc only for native162m legacy_s2 on GPUs 4,5.
set -u
set -o pipefail
trap '' HUP

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
EVALD=$WORKDIR/runs/train_s3_sense_16k_whisper_layerweighted_native162m_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2/eval
ASRD=$EVALD/urgent2026
IMG=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:espnet
MODEL=/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf
LOG=$EVALD/_asr_only_45.log

log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
set_status() { printf '%s\t%s\n' "$(date -Is)" "$*" >"$EVALD/_eval_run.status"; }

log "ASR-only restart on GPUs 4,5"
set_status "ASR_TRANSCRIBE njobs=2 gpus=4,5"

pids=()
i=1
for gpu in 4 5; do
  log "ASR gpu=$gpu job=$i/2"
  docker run --rm --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 -w "$WORKDIR" "$IMG" \
    python -m evaluation.urgent2026 transcribe \
      --enhanced-scp "$ASRD/enhanced.scp" \
      --text "$ASRD/text" \
      --utt2lang "$ASRD/utt2lang" \
      --device cuda \
      --model-tag "$MODEL" \
      --cache "$ASRD/transcripts.jsonl" \
      --num-splits 2 \
      --job "$i" \
      --resume \
    >"$ASRD/_asr.job${i}.gpu${gpu}.log" 2>&1 &
  pids+=($!)
  i=$((i + 1))
done

fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    fail=1
  fi
done

if [[ "$fail" -ne 0 ]]; then
  log "ASR FAIL"
  set_status "ENDED fail=1 ASR"
  exit 1
fi

log "ASR score"
docker run --rm -w "$WORKDIR" "$IMG" \
  python -m evaluation.urgent2026 score \
    --cache "$ASRD/transcripts.1.jsonl" "$ASRD/transcripts.2.jsonl" \
    --output-dir "$ASRD" | tee -a "$LOG"

set_status "ENDED fail=0"
log "DONE"
cat "$ASRD/RESULTS.txt" | tee -a "$LOG"
