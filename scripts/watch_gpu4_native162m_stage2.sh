#!/usr/bin/env bash
# Wait until GPU 4 stays idle (low VRAM + zero util) for IDLE_MINUTES, then launch Stage 2.
set -u
set -o pipefail

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
GPU=4
STAGE2_CONFIG=configs/train_varlen_s3_sense_16k_whisper_lw_native162m_stage2.yaml
IDLE_MINUTES=${IDLE_MINUTES:-5}
POLL_SEC=${POLL_SEC:-30}
IDLE_MEM_MIB=${IDLE_MEM_MIB:-500}
MAX_GPU_UTIL=${MAX_GPU_UTIL:-0}

LOG="$WORKDIR/runs/_watch_gpu4_native162m_stage2.log"
PIDFILE="$WORKDIR/runs/_watch_gpu4_native162m_stage2.pid"
LOCK="$WORKDIR/runs/_watch_gpu4_native162m_stage2.lock"

mkdir -p "$WORKDIR/runs"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another watch instance holds $LOCK" >&2
  exit 1
fi

echo $$ >"$PIDFILE"
cd "$WORKDIR"
exec > >(tee -a "$LOG") 2>&1

log() { echo "[$(date -Is)] $*"; }

gpu_snapshot() {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
    --format=csv,noheader,nounits -i "$GPU"
}

gpu_idle() {
  local line idx mem util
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
  pgrep -f "train.py --config ${STAGE2_CONFIG}" >/dev/null
}

log "===== GPU4 STAGE2 WATCH START pid=$$ host=$(hostname) ====="
log "gpu=$GPU idle_minutes=$IDLE_MINUTES poll_sec=$POLL_SEC mem_mib<$IDLE_MEM_MIB util<=$MAX_GPU_UTIL"
gpu_snapshot | while IFS=',' read -r idx mem util; do
  log "initial gpu=${idx// /} mem_mib=${mem// /} util=${util// /}"
done

if stage2_running; then
  log "Stage 2 already running; exiting watch"
  exit 0
fi

idle_since=""
required_sec=$((IDLE_MINUTES * 60))

while true; do
  if stage2_running; then
    log "Stage 2 started elsewhere; exiting watch"
    exit 0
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
        log "GPU $GPU idle for ${IDLE_MINUTES} minutes; launching Stage 2"
        export CUDA_VISIBLE_DEVICES=$GPU
        exec accelerate launch \
          --num_processes 1 \
          train.py \
          --config "$STAGE2_CONFIG"
      fi
      log "still idle elapsed=${elapsed}s remaining=${remaining}s"
    fi
  else
    if [[ -n "$idle_since" ]]; then
      log "GPU activity detected; idle timer reset"
    fi
    idle_since=""
    gpu_snapshot | while IFS=',' read -r idx mem util; do
      log "busy gpu=${idx// /} mem_mib=${mem// /} util=${util// /}"
    done
  fi
  sleep "$POLL_SEC"
done
