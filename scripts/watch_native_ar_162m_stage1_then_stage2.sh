#!/usr/bin/env bash
# Detached Stage 1 → Stage 2 watcher for Native AR 162M.
# Waits for checkpoint_step_00050000.pt, then launches Stage 2 on GPU 7
# once that GPU stays idle. Survives SSH hangup (run under setsid/nohup).
set -u
set -o pipefail
trap '' HUP

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
GPU=7
IMG=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:v1.4
STAGE1_RUN="$WORKDIR/runs/train_s3_sense_16k_whisper_layerweighted_native_ar_162m"
STAGE1_CKPT="$STAGE1_RUN/checkpoint_step_00050000.pt"
STAGE1_RESUME="$STAGE1_RUN/latest.pt"
STAGE2_CONFIG=configs/ar/train_native_audio_ar_162m_stage2.yaml
STAGE2_LOG="$WORKDIR/runs/native_ar_162m_stage2_gpu${GPU}.log"
POLL_SEC=${POLL_SEC:-30}
IDLE_MINUTES=${IDLE_MINUTES:-2}
IDLE_MEM_MIB=${IDLE_MEM_MIB:-500}
MAX_GPU_UTIL=${MAX_GPU_UTIL:-0}

LOG="$WORKDIR/runs/_watch_native_ar_162m_stage1_then_stage2.log"
PIDFILE="$WORKDIR/runs/_watch_native_ar_162m_stage1_then_stage2.pid"
LOCK="$WORKDIR/runs/_watch_native_ar_162m_stage1_then_stage2.lock"

mkdir -p "$WORKDIR/runs"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another Native AR stage1->stage2 watch instance holds $LOCK" >&2
  exit 1
fi

echo $$ >"$PIDFILE"
cd "$WORKDIR"
exec >>"$LOG" 2>&1

log() { echo "[$(date -Is)] $*"; }

gpu_snapshot() {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
    --format=csv,noheader,nounits -i "$GPU"
}

gpu_idle() {
  local idx mem util
  while IFS=',' read -r idx mem util; do
    idx=${idx// /}
    mem=${mem// /}
    util=${util// /}
    if (( mem >= IDLE_MEM_MIB || util > MAX_GPU_UTIL )); then
      return 1
    fi
  done < <(gpu_snapshot)
}

stage2_running() {
  pgrep -f "enhance_ar.train --config ${STAGE2_CONFIG}" >/dev/null
}

ckpt50k_ready() {
  [[ -s "$STAGE1_CKPT" ]] && [[ ! -e "${STAGE1_CKPT}.tmp" ]]
}

highest_ckpt_name() {
  ls -1 "$STAGE1_RUN"/checkpoint_step_*.pt 2>/dev/null \
    | sed 's/.*checkpoint_step_//;s/\.pt$//' \
    | sort -n \
    | tail -1
}

log "===== NATIVE AR STAGE1->STAGE2 WATCH START pid=$$ host=$(hostname) ====="
log "watching $STAGE1_CKPT"
log "will launch Stage 2 on GPU $GPU after idle_minutes=$IDLE_MINUTES"
gpu_snapshot | while IFS=',' read -r idx mem util; do
  log "initial gpu=${idx// /} mem_mib=${mem// /} util=${util// /}"
done

if stage2_running; then
  log "Stage 2 already running; exiting watch"
  exit 0
fi
if [[ -d "$WORKDIR/runs/train_s3_sense_16k_whisper_layerweighted_native_ar_162m_stage2" ]] \
  && [[ -s "$WORKDIR/runs/train_s3_sense_16k_whisper_layerweighted_native_ar_162m_stage2/latest.pt" ]]; then
  log "Stage 2 run directory already has latest.pt; exiting watch"
  exit 0
fi

idle_since=""
required_sec=$((IDLE_MINUTES * 60))

while true; do
  if stage2_running; then
    log "Stage 2 started elsewhere; exiting watch"
    exit 0
  fi

  if ! ckpt50k_ready; then
    idle_since=""
    latest=$(highest_ckpt_name)
    if [[ -n "$latest" ]]; then
      log "waiting for 50k checkpoint | highest=checkpoint_step_${latest}.pt"
    else
      log "waiting for 50k checkpoint"
    fi
    sleep "$POLL_SEC"
    continue
  fi

  log "found 50k checkpoint: $STAGE1_CKPT"
  resume="$STAGE1_CKPT"
  if [[ -s "$STAGE1_RESUME" ]]; then
    resume="$STAGE1_RESUME"
  fi

  if gpu_idle; then
    now=$(date +%s)
    if [[ -z "$idle_since" ]]; then
      idle_since=$now
      log "GPU $GPU idle; ${IDLE_MINUTES}-minute timer started"
    else
      elapsed=$((now - idle_since))
      remaining=$((required_sec - elapsed))
      if (( elapsed >= required_sec )); then
        log "GPU $GPU idle for ${IDLE_MINUTES} minutes; launching Stage 2 resume=$resume"
        log "docker log: $STAGE2_LOG"
        exec docker run --rm --gpus "device=${GPU}" \
          -e CUDA_VISIBLE_DEVICES=0 \
          -e WANDB_MODE=online \
          --shm-size=16g \
          -w "$WORKDIR" \
          "$IMG" \
          python -m enhance_ar.train \
            --config "$STAGE2_CONFIG" \
            --resume "$resume" \
          >>"$STAGE2_LOG" 2>&1
      fi
      log "50k ready; GPU still idle elapsed=${elapsed}s remaining=${remaining}s"
    fi
  else
    if [[ -n "$idle_since" ]]; then
      log "GPU $GPU activity detected; idle timer reset"
    fi
    idle_since=""
    gpu_snapshot | while IFS=',' read -r idx mem util; do
      log "50k ready; GPU busy gpu=${idx// /} mem_mib=${mem// /} util=${util// /}"
    done
  fi
  sleep "$POLL_SEC"
done
