#!/usr/bin/env bash
# Full URGENT2026 eval for a flat .flac (or .wav) directory (AnyEnhance-style).
# Usage: eval_urgent2026_flac_dir.sh <audio_dir> [gpu_csv]
# Writes to <audio_dir>/eval/  (not sibling of wav/).
set -u
set -o pipefail
trap '' HUP

AUD=${1:?audio directory with fileid_*.flac or .wav}
GPU_LIST=${2:-0,1,2,3,4,5,6,7}

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
DATA=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/data/non_blind
REF_ROOT=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label
SPK1="$REF_ROOT/data/non_blind/spk1.scp"
IMG_Q=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:v1.3
IMG_ASR=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:espnet
MODEL="/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf"
WAVLM_SH="$WORKDIR/evaluation/speaker_sim_wavlm.sh"
EXPECTED=1023

AUD=$(cd "$AUD" && pwd)
EVALD="$AUD/eval"
mkdir -p "$EVALD"
LOG="$EVALD/_eval_run.log"
STATUS="$EVALD/_eval_run.status"

IFS=',' read -r -a GPUS <<<"$GPU_LIST"
NJOB=${#GPUS[@]}
if [[ "$NJOB" -lt 5 ]]; then
  echo "need at least 5 GPUs (quality + two SpkSim); got $NJOB" >&2
  exit 2
fi

exec > >(tee -a "$LOG") 2>&1
echo "===== START $(date -Is) pid=$$ aud=$AUD gpus=${GPUS[*]} ====="
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv || true

log() { echo "[$(date -Is)] $*"; }
set_status() { printf '%s\t%s\n' "$(date -Is)" "$*" >"$STATUS"; }
done_json() { [[ -s "$1" ]] && grep -q '{.*}' "$1"; }
dnsmos_ok() { [[ -s "$1" ]] && grep -q '"P808"' "$1"; }

quality_docker() {
  local gpu=$1
  shift
  docker run --rm --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 -w "$WORKDIR" "$IMG_Q" "$@"
}

asr_docker() {
  local gpu=$1
  shift
  docker run --rm --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 -w "$WORKDIR" "$IMG_ASR" "$@"
}

run_dnsmos() {
  local gpu=$1
  docker run --rm -i --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 -w "$WORKDIR" "$IMG_Q" python - <<PY
import concurrent.futures

class _Limited(concurrent.futures.ThreadPoolExecutor):
    def __init__(self, *a, **k):
        k["max_workers"] = 1
        super().__init__(*a, **k)

concurrent.futures.ThreadPoolExecutor = _Limited
from evaluation.dnsmos import DEFAULT_DNSMOS_PATH, calculate_dnsmos_score
summary = calculate_dnsmos_score(
    r"$AUD",
    dnsmos_path=DEFAULT_DNSMOS_PATH,
    csv_path=r"$EVALD/_dnsmos.csv",
    json_path=r"$EVALD/_dnsmos.json",
)
print("DNSMOS", summary, flush=True)
PY
}

run_nisqa() {
  local gpu=$1
  quality_docker "$gpu" python -m evaluation.nisqa \
    -t "$AUD" --device cuda --batch-size 16 --output-dir "$EVALD"
}

run_utmos() {
  local gpu=$1
  quality_docker "$gpu" python -m evaluation.utmos \
    -t "$AUD" --device cuda --output-dir "$EVALD" \
    --cache-dir "$WORKDIR/evaluation/UTMOS_CACHE"
}

prepare_scps() {
  # Prefer .flac if present, else .wav (AnyEnhance outputs flac).
  : >"$EVALD/enhanced.scp"
  local missing=0 n=0 id path
  while read -r id _; do
    n=$((n + 1))
    if [[ -f "$AUD/${id}.flac" ]]; then
      path="$AUD/${id}.flac"
    elif [[ -f "$AUD/${id}.wav" ]]; then
      path="$AUD/${id}.wav"
    else
      log "MISSING $AUD/${id}.{flac,wav}"
      missing=$((missing + 1))
      continue
    fi
    printf '%s %s\n' "$id" "$path" >>"$EVALD/enhanced.scp"
  done <"$DATA/wav.scp"
  awk -v root="$REF_ROOT" '{printf "%s %s/%s\n", $1, root, $2}' "$SPK1" >"$EVALD/reference_clean.scp"
  if [[ "$n" -ne "$EXPECTED" || "$missing" -ne 0 ]]; then
    log "enhanced.scp invalid n=$n expected=$EXPECTED missing=$missing"
    return 1
  fi
  log "enhanced.scp ok n=$n"
}

run_rawnet3() {
  local gpu=$1
  docker run --rm --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 -w "$WORKDIR" "$IMG_ASR" \
    python -m evaluation.urgent2026_spksim \
      --ref-scp "$EVALD/reference_clean.scp" \
      --enhanced-scp "$EVALD/enhanced.scp" \
      --model-tag /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/voxcelebs12_rawnet3 \
      --device cuda \
      --output-dir "$EVALD"
}

run_wavlm() {
  local gpu=$1
  bash "$WAVLM_SH" \
    --ref-scp "$SPK1" \
    --ref-root "$REF_ROOT" \
    --enhanced-dir "$AUD" \
    --output-dir "$EVALD" \
    --gpu "$gpu"
}

prepare_asr() {
  local asrd="$EVALD/urgent2026"
  mkdir -p "$asrd"
  cp -f "$DATA/text" "$asrd/text"
  cp -f "$DATA/utt2lang" "$asrd/utt2lang"
  cp -f "$EVALD/enhanced.scp" "$asrd/enhanced.scp"
}

run_asr() {
  local asrd="$EVALD/urgent2026"
  prepare_asr
  local pids=() i gpu job
  for i in "${!GPUS[@]}"; do
    gpu=${GPUS[$i]}
    job=$((i + 1))
    log "ASR gpu=$gpu job=$job/$NJOB"
    asr_docker "$gpu" python -m evaluation.urgent2026 transcribe \
      --enhanced-scp "$asrd/enhanced.scp" \
      --text "$asrd/text" \
      --utt2lang "$asrd/utt2lang" \
      --device cuda \
      --model-tag "$MODEL" \
      --cache "$asrd/transcripts.jsonl" \
      --num-splits "$NJOB" \
      --job "$job" \
      --resume &
    pids+=("$!")
  done
  local fail=0 pid
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done
  if [[ "$fail" -ne 0 ]]; then
    log "ASR transcribe failed"
    return 1
  fi
  local caches=()
  for job in $(seq 1 "$NJOB"); do
    caches+=("$asrd/transcripts.${job}.jsonl")
  done
  docker run --rm -w "$WORKDIR" "$IMG_ASR" \
    python -m evaluation.urgent2026 score \
      --cache "${caches[@]}" \
      --output-dir "$asrd"
}

fail=0
set_status "PREPARE"
if ! prepare_scps; then
  log "FAIL prepare"
  exit 1
fi

pids=()
if dnsmos_ok "$EVALD/_dnsmos.json"; then
  log "SKIP DNSMOS"
else
  log "DNSMOS gpu=${GPUS[0]}"
  run_dnsmos "${GPUS[0]}" &
  pids+=("$!")
fi
if done_json "$EVALD/_nisqa.json"; then
  log "SKIP NISQA"
else
  log "NISQA gpu=${GPUS[1]}"
  run_nisqa "${GPUS[1]}" &
  pids+=("$!")
fi
if done_json "$EVALD/_utmos.json"; then
  log "SKIP UTMOS"
else
  log "UTMOS gpu=${GPUS[2]}"
  run_utmos "${GPUS[2]}" &
  pids+=("$!")
fi
if done_json "$EVALD/urgent2026_spksim.json"; then
  log "SKIP RawNet3"
else
  log "RawNet3 gpu=${GPUS[3]}"
  run_rawnet3 "${GPUS[3]}" &
  pids+=("$!")
fi
if done_json "$EVALD/wavlm_large_sim.json"; then
  log "SKIP WavLM"
else
  log "WavLM gpu=${GPUS[4]}"
  run_wavlm "${GPUS[4]}" &
  pids+=("$!")
fi

set_status "QUALITY+SPKSIM"
for pid in "${pids[@]+"${pids[@]}"}"; do
  if ! wait "$pid"; then
    fail=1
    log "FAIL a phase-1 job pid=$pid"
  fi
done

if done_json "$EVALD/urgent2026/urgent2026_metrics.json"; then
  log "SKIP ASR"
else
  set_status "ASR"
  if ! run_asr; then
    fail=1
    log "FAIL ASR"
  fi
fi

if [[ "$fail" -ne 0 ]]; then
  set_status "ENDED fail=1"
  log "===== END $(date -Is) FAIL ====="
  exit 1
fi
set_status "ENDED fail=0"
log "===== END $(date -Is) OK ====="
for f in \
  "$EVALD/_dnsmos.json" \
  "$EVALD/_nisqa.json" \
  "$EVALD/_utmos.json" \
  "$EVALD/urgent2026_spksim.json" \
  "$EVALD/wavlm_large_sim.json" \
  "$EVALD/urgent2026/urgent2026_metrics.json"
do
  if [[ -s "$f" ]]; then
    echo "---- $f ----"
    cat "$f"
    echo
  fi
done
exit 0
