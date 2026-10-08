#!/usr/bin/env bash
# Wait until GPUs 0-3 stay idle (low VRAM + zero util) for IDLE_MINUTES, then launch training.
set -u
set -o pipefail

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
GPUS=(0 1 2 3)
IDLE_MINUTES=${IDLE_MINUTES:-5}
POLL_SEC=${POLL_SEC:-30}
IDLE_MEM_MIB=${IDLE_MEM_MIB:-500}
MAX_GPU_UTIL=${MAX_GPU_UTIL:-0}

LOG="$WORKDIR/runs/_watch_gpus0123_lora128_stage1.log"
PIDFILE="$WORKDIR/runs/_watch_gpus0123_lora128_stage1.pid"
LOCK="$WORKDIR/runs/_watch_gpus0123_lora128_stage1.lock"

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
    --format=csv,noheader,nounits -i "$(IFS=,; echo "${GPUS[*]}")"
}

all_idle() {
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

log "===== WATCH START pid=$$ host=$(hostname) ====="
log "gpus=${GPUS[*]} idle_minutes=$IDLE_MINUTES poll_sec=$POLL_SEC mem_mib<$IDLE_MEM_MIB util<=$MAX_GPU_UTIL"
gpu_snapshot | while IFS=',' read -r idx mem util; do
  log "initial gpu=${idx// /} mem_mib=${mem// /} util=${util// /}"
done

idle_since=""
required_sec=$((IDLE_MINUTES * 60))

while true; do
  if all_idle; then
    now=$(date +%s)
    if [[ -z "$idle_since" ]]; then
      idle_since=$now
      log "all target GPUs idle; 5-minute timer started"
    else
      elapsed=$((now - idle_since))
      remaining=$((required_sec - elapsed))
      if (( elapsed >= required_sec )); then
        log "idle for ${IDLE_MINUTES} minutes; launching training"
        export CUDA_VISIBLE_DEVICES=0,1,2,3
        exec accelerate launch \
          --multi_gpu \
          --num_processes 4 \
          --main_process_port 29501 \
          train.py \
          --config configs/train_varlen_s3_sense_16k_wavlm_lw_lora128_stage1.yaml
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
