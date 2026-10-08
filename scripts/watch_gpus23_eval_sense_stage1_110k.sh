#!/usr/bin/env bash
# Poll GPU 2+3; when sustained idle and wavs are ready, reorganize into wav/ and run URGENT+AATC eval.
set -u
set -o pipefail

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
BASE=/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE/SenSE_LLM_Base_online_16k_stage1
PIPE="$BASE/pipeline_infer_110000step_chunked_cfm9000step"
URGENT_DS="$PIPE/urgent2026_simulation_non_blind"
AATC_DS="$PIPE/aatc_testset_v1"
URGENT_WAV="$URGENT_DS/wav"
AATC_WAV="$AATC_DS/wav"
GPUS=2,3
GPU_LIST=(2 3)

URGENT_EXPECTED=1023
AATC_EXPECTED=300
IDLE_MINUTES=${IDLE_MINUTES:-2}
POLL_SEC=${POLL_SEC:-60}
MAX_GPU_UTIL=${MAX_GPU_UTIL:-10}
MIN_FREE_MIB=${MIN_FREE_MIB:-20000}

LOG="$BASE/_watch_gpus23_eval_110k.log"
PIDFILE="$BASE/_watch_gpus23_eval_110k.pid"
LOCK="$BASE/_watch_gpus23_eval_110k.lock"
STATUS="$BASE/_eval_110k_both_23.status"
MASTER_LOG="$BASE/_eval_110k_both_23.log"

mkdir -p "$BASE"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another instance holds $LOCK" >&2
  exit 1
fi

echo $$ >"$PIDFILE"
exec > >(tee -a "$LOG") 2>&1

log() { echo "[$(date -Is)] $*"; }

gpu_line() {
  local gpu=$1
  nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu \
    --format=csv,noheader,nounits -i "$gpu"
}

gpus_idle() {
  local gpu mem free util
  for gpu in "${GPU_LIST[@]}"; do
    IFS=',' read -r _ mem free util < <(gpu_line "$gpu")
    mem=${mem// /}
    free=${free// /}
    util=${util// /}
    if (( util > MAX_GPU_UTIL || free < MIN_FREE_MIB )); then
      return 1
    fi
  done
  return 0
}

gpu_status() {
  local gpu
  for gpu in "${GPU_LIST[@]}"; do
    IFS=',' read -r idx mem free util < <(gpu_line "$gpu")
    log "gpu=${idx// /} mem_mib=${mem// /} free_mib=${free// /} util=${util// /}"
  done
}

count_wavs() {
  local dir=$1
  find "$dir" -maxdepth 1 -name '*.wav' 2>/dev/null | wc -l
}

data_ready() {
  local u a
  u=$(count_wavs "$URGENT_WAV")
  a=$(count_wavs "$AATC_WAV")
  log "wav counts urgent=$u/$URGENT_EXPECTED aatc=$a/$AATC_EXPECTED"
  [[ "$u" -ge "$URGENT_EXPECTED" && "$a" -ge "$AATC_EXPECTED" ]]
}

eval_already_done() {
  [[ -f "$STATUS" ]] && grep -q '^ENDED' "$STATUS"
}

reorganize_dataset() {
  local ds=$1 wavdir=$2 pattern=$3
  mkdir -p "$wavdir"
  local moved=0 f
  for f in "$ds"/$pattern; do
    [[ -f "$f" ]] || continue
    mv "$f" "$wavdir/"
    moved=$((moved + 1))
  done
  log "reorganized $ds moved=$moved -> $wavdir"
}

reorganize_all() {
  reorganize_dataset "$URGENT_DS" "$URGENT_WAV" 'fileid_*.wav'
  reorganize_dataset "$AATC_DS" "$AATC_WAV" '*.wav'
}

run_eval() {
  log "===== EVAL START $(date -Is) ====="
  {
    echo "START $(date -Is)"
    echo "===== EVAL $(date -Is) gpus=$GPUS pipe=$PIPE =====" >>"$MASTER_LOG"
    echo URGENT >>"$STATUS"
    bash "$WORKDIR/scripts/eval_urgent2026_2gpu.sh" "$URGENT_WAV" "$GPUS" >>"$MASTER_LOG" 2>&1
    u=$?
    echo "URGENT_EXIT=$u" >>"$STATUS"
    echo "===== URGENT EXIT $u $(date -Is) =====" >>"$MASTER_LOG"
    echo AATC >>"$STATUS"
    bash "$WORKDIR/scripts/eval_aatc_quality_spksim.sh" "$AATC_WAV" "$GPUS" >>"$MASTER_LOG" 2>&1
    a=$?
    echo "AATC_EXIT=$a" >>"$STATUS"
    echo "===== AATC EXIT $a $(date -Is) =====" >>"$MASTER_LOG"
    echo "ENDED u=$u a=$a $(date -Is)" >>"$STATUS"
    exit $(( u != 0 || a != 0 ))
  }
}

log "===== WATCH START pid=$$ host=$(hostname) ====="
log "pipe=$PIPE gpus=$GPUS idle_min=${IDLE_MINUTES} poll=${POLL_SEC}s util<=${MAX_GPU_UTIL} free>=${MIN_FREE_MIB}MiB"
gpu_status

if eval_already_done; then
  log "eval already ENDED; exiting"
  exit 0
fi

idle_since=""
required_sec=$((IDLE_MINUTES * 60))

while true; do
  if eval_already_done; then
    log "eval completed; exiting watch"
    exit 0
  fi

  reorganize_all

  if ! data_ready; then
    idle_since=""
    log "inference not complete yet; sleeping ${POLL_SEC}s"
    sleep "$POLL_SEC"
    continue
  fi

  if gpus_idle; then
    now=$(date +%s)
    if [[ -z "$idle_since" ]]; then
      idle_since=$now
      log "GPUs idle; ${IDLE_MINUTES}-minute timer started"
    else
      elapsed=$((now - idle_since))
      if (( elapsed >= required_sec )); then
        log "GPUs idle for ${IDLE_MINUTES} minutes; launching eval"
        run_eval
        log "===== WATCH DONE $(date -Is) ====="
        exit 0
      fi
      log "still idle elapsed=${elapsed}s need=${required_sec}s"
    fi
  else
    if [[ -n "$idle_since" ]]; then
      log "GPU activity detected; idle timer reset"
    fi
    idle_since=""
    gpu_status
  fi

  sleep "$POLL_SEC"
done
