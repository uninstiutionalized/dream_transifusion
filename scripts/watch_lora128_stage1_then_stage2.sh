#!/usr/bin/env bash
# Wait for LoRA-r128 Stage 1 to finish, then launch Stage 2 on GPUs 0-3.
set -u
set -o pipefail

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
STAGE1_CONFIG=configs/train_varlen_s3_sense_16k_wavlm_lw_lora128_stage1.yaml
STAGE2_CONFIG=configs/train_varlen_s3_sense_16k_wavlm_lw_lora128_stage2.yaml
STAGE1_RUN=runs/train_s3_sense_16k_wavlm_layerweighted_lora128
STAGE1_CKPT="$STAGE1_RUN/checkpoint_step_00050000.pt"
STAGE1_RESUME="$STAGE1_RUN/latest.pt"
STAGE1_LOG="$WORKDIR/runs/_watch_gpus0123_lora128_stage1.log"
POLL_SEC=${POLL_SEC:-60}

LOG="$WORKDIR/runs/_watch_lora128_stage1_then_stage2.log"
PIDFILE="$WORKDIR/runs/_watch_lora128_stage1_then_stage2.pid"
LOCK="$WORKDIR/runs/_watch_lora128_stage1_then_stage2.lock"

mkdir -p "$WORKDIR/runs"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another stage1->stage2 watch instance holds $LOCK" >&2
  exit 1
fi

echo $$ >"$PIDFILE"
cd "$WORKDIR"
exec > >(tee -a "$LOG") 2>&1

log() { echo "[$(date -Is)] $*"; }

stage1_running() {
  pgrep -f "train.py --config ${STAGE1_CONFIG}" >/dev/null
}

stage2_running() {
  pgrep -f "train.py --config ${STAGE2_CONFIG}" >/dev/null
}

stage1_done_in_log() {
  [[ -f "$STAGE1_LOG" ]] && grep -q "training done | final checkpoint: ${STAGE1_RUN}/checkpoint_step_00050000.pt" "$STAGE1_LOG"
}

resume_ready() {
  [[ -s "$STAGE1_RESUME" || -s "$STAGE1_CKPT" ]]
}

stage1_complete() {
  if stage1_done_in_log; then
    return 0
  fi
  if [[ -s "$STAGE1_CKPT" ]] && ! stage1_running; then
    return 0
  fi
  return 1
}

latest_step() {
  if [[ -f "$STAGE1_LOG" ]]; then
    grep -oE 'step=[0-9]+' "$STAGE1_LOG" | tail -1 | cut -d= -f2
  fi
}

log "===== STAGE1->STAGE2 WATCH START pid=$$ host=$(hostname) ====="
log "waiting for Stage 1 to finish: $STAGE1_CONFIG"
log "will launch Stage 2 with resume=$STAGE1_RESUME"

if stage2_running; then
  log "Stage 2 already running; exiting watch"
  exit 0
fi

while true; do
  if stage1_complete; then
    if ! resume_ready; then
      log "Stage 1 appears done but resume checkpoint missing; waiting"
      sleep "$POLL_SEC"
      continue
    fi
    if stage1_running; then
      log "Stage 1 completion detected but processes still exiting; waiting"
      sleep "$POLL_SEC"
      continue
    fi
    log "Stage 1 complete; launching Stage 2 on GPUs 0-3"
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    exec accelerate launch \
      --multi_gpu \
      --num_processes 4 \
      --main_process_port 29501 \
      train.py \
      --config "$STAGE2_CONFIG" \
      --resume "$STAGE1_RESUME"
  fi

  step=$(latest_step || true)
  if stage1_running; then
    log "Stage 1 still training${step:+ | step=$step / 50000}"
  else
    log "Stage 1 process not running yet${step:+ | last logged step=$step}; waiting for completion signal"
  fi
  sleep "$POLL_SEC"
done
