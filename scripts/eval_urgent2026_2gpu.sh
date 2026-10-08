#!/usr/bin/env bash
# Full URGENT2026 eval on 2 GPUs: DNSMOS, NISQA, UTMOS, RawNet3, WavLM, then OWSM CAcc.
set -u
set -o pipefail

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
WAV=${1:-$WORKDIR/runs/train_s3_sense_16k_wavlm_layerweighted_lora64_stage2/inference_90kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/wav}
GPUS=${2:-4,5}

WAV=$(cd "$WAV" && pwd)
EVALD="$(dirname "$WAV")/eval"
DATA=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/data/non_blind
REF_ROOT=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label
SPK1="$REF_ROOT/data/non_blind/spk1.scp"
IMG_Q=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:v1.3
IMG_ASR=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:espnet
MODEL="/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf"
WAVLM_SH="$WORKDIR/evaluation/speaker_sim_wavlm.sh"
LOG="$EVALD/_eval_run.log"
STATUS="$EVALD/_eval_run.status"
FAILFILE="$EVALD/_eval_run.fail"
JOBQUEUE="$EVALD/_eval_run.jobs"
EXPECTED=1023

mkdir -p "$EVALD"
exec > >(tee -a "$LOG") 2>&1
echo "===== START $(date -Is) pid=$$ wav=$WAV ====="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv || true

log() { echo "[$(date -Is)] $*"; }
set_status() { printf '%s\t%s\n' "$(date -Is)" "$*" >"$STATUS"; }
metric_done() { [[ -s "$1" ]]; }
dnsmos_done() { [[ -s "$1" ]] && grep -q '"P808"' "$1"; }

IFS=',' read -r -a GPU_LIST <<<"$GPUS"
NJOB=${#GPU_LIST[@]}

prepare_scps() {
  awk -v d="$WAV" '{printf "%s %s/%s.wav\n", $1, d, $1}' "$DATA/wav.scp" >"$EVALD/enhanced.scp"
  awk -v root="$REF_ROOT" '{printf "%s %s/%s\n", $1, root, $2}' "$SPK1" >"$EVALD/reference_clean.scp"
  local n=0 missing=0 path
  while read -r _id path; do
    n=$((n + 1))
    [[ -f "$path" ]] || { log "MISSING $path"; missing=$((missing + 1)); }
  done <"$EVALD/enhanced.scp"
  if [[ "$n" -ne "$EXPECTED" || "$missing" -ne 0 ]]; then
    log "enhanced.scp invalid n=$n expected=$EXPECTED missing=$missing"
    return 1
  fi
  log "SCPs OK n=$EXPECTED"
}

quality_docker() {
  local gpu=$1; shift
  docker run --rm --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 -w "$WORKDIR" "$IMG_Q" "$@"
}

run_dnsmos() {
  docker run --rm -i --gpus "device=$1" -e CUDA_VISIBLE_DEVICES=0 \
    -e DNSMOS_WORKERS="${DNSMOS_WORKERS:-4}" -e DNSMOS_SERIAL_ONNX="${DNSMOS_SERIAL_ONNX:-0}" \
    -w "$WORKDIR" "$IMG_Q" python - <<PY
import os
from evaluation.dnsmos import DEFAULT_DNSMOS_PATH, calculate_dnsmos_score
print("DNSMOS", calculate_dnsmos_score(
    r"$WAV", dnsmos_path=DEFAULT_DNSMOS_PATH,
    csv_path=r"$EVALD/_dnsmos.csv", json_path=r"$EVALD/_dnsmos.json",
    workers=int(os.environ.get("DNSMOS_WORKERS", "4"))), flush=True)
PY
}

run_nisqa() {
  quality_docker "$1" python -m evaluation.nisqa -t "$WAV" --device cuda --batch-size 16 --output-dir "$EVALD"
}

run_utmos() {
  quality_docker "$1" python -m evaluation.utmos -t "$WAV" --device cuda --output-dir "$EVALD" \
    --cache-dir "$WORKDIR/evaluation/UTMOS_CACHE"
}

run_rawnet3() {
  docker run --rm --gpus "device=$1" -e CUDA_VISIBLE_DEVICES=0 -w "$WORKDIR" "$IMG_ASR" \
    python -m evaluation.urgent2026_spksim \
      --ref-scp "$EVALD/reference_clean.scp" \
      --enhanced-scp "$EVALD/enhanced.scp" \
      --model-tag /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/voxcelebs12_rawnet3 \
      --device cuda --output-dir "$EVALD"
}

run_wavlm() {
  bash "$WAVLM_SH" \
    --ref-scp "$SPK1" --ref-root "$REF_ROOT" \
    --enhanced-scp "$EVALD/enhanced.scp" \
    --output-dir "$EVALD" --gpu "$1"
}

run_metric_job() {
  local metric=$1 gpu=$2
  log "$metric gpu=$gpu"
  set_status "RUNNING $metric gpu=$gpu"
  case "$metric" in
    dnsmos) dnsmos_done "$EVALD/_dnsmos.json" && { log SKIP; return 0; }; run_dnsmos "$gpu" ;;
    nisqa) metric_done "$EVALD/_nisqa.json" && { log SKIP; return 0; }; run_nisqa "$gpu" ;;
    utmos) metric_done "$EVALD/_utmos.json" && { log SKIP; return 0; }; run_utmos "$gpu" ;;
    rawnet3) metric_done "$EVALD/urgent2026_spksim.json" && { log SKIP; return 0; }; run_rawnet3 "$gpu" ;;
    wavlm) metric_done "$EVALD/wavlm_large_sim.json" && { log SKIP; return 0; }; run_wavlm "$gpu" ;;
    *) return 1 ;;
  esac
}

take_job() {
  local line=""
  {
    flock 8
    if [[ -s "$JOBQUEUE" ]]; then
      line=$(head -n1 "$JOBQUEUE")
      tail -n +2 "$JOBQUEUE" >"${JOBQUEUE}.tmp"
      mv "${JOBQUEUE}.tmp" "$JOBQUEUE"
    fi
  } 8>>"${JOBQUEUE}.lock"
  printf '%s' "$line"
}

gpu_worker() {
  local gpu=$1 metric
  while true; do
    metric=$(take_job)
    [[ -z "$metric" ]] && break
    if ! run_metric_job "$metric" "$gpu"; then
      log "FAIL $metric"; echo "$metric" >>"$FAILFILE"
    else
      log "OK $metric"
    fi
  done
  log "worker gpu=$gpu idle"
}

run_asr() {
  local asrd="$EVALD/urgent2026"
  mkdir -p "$asrd"
  if metric_done "$asrd/urgent2026_metrics.json"; then
    log "SKIP ASR"
    return 0
  fi
  cp -f "$DATA/text" "$asrd/text"
  cp -f "$DATA/utt2lang" "$asrd/utt2lang"
  cp -f "$EVALD/enhanced.scp" "$asrd/enhanced.scp"
  set_status "ASR_TRANSCRIBE njobs=$NJOB"
  local pids=() i gpu job
  for i in "${!GPU_LIST[@]}"; do
    gpu=${GPU_LIST[$i]}
    job=$((i + 1))
    log "ASR gpu=$gpu job=$job/$NJOB"
    docker run --rm --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 -w "$WORKDIR" "$IMG_ASR" \
      python -m evaluation.urgent2026 transcribe \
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
    wait "$pid" || fail=1
  done
  [[ "$fail" -eq 0 ]] || return 1
  # urgent2026.py only suffixes ".${job}" when num_splits > 1
  local caches=()
  if [[ "$NJOB" -eq 1 ]]; then
    caches+=("$asrd/transcripts.jsonl")
  else
    for job in $(seq 1 "$NJOB"); do
      caches+=("$asrd/transcripts.${job}.jsonl")
    done
  fi
  set_status "ASR_SCORE"
  docker run --rm -w "$WORKDIR" "$IMG_ASR" \
    python -m evaluation.urgent2026 score \
      --cache "${caches[@]}" \
      --output-dir "$asrd" || return 1
}

# ---- main ----
set_status "PREPARE"
if ! prepare_scps; then
  set_status "FAIL prepare"; exit 1
fi

: >"$FAILFILE"
: >"$JOBQUEUE"
for metric in dnsmos nisqa utmos rawnet3 wavlm; do
  printf '%s\n' "$metric" >>"$JOBQUEUE"
done

log "phase1 queue=5 gpus=${GPU_LIST[*]}"
set_status "QUALITY+SPKSIM"
workers=()
for gpu in "${GPU_LIST[@]}"; do
  gpu_worker "$gpu" &
  workers+=("$!")
done
fail=0
for pid in "${workers[@]}"; do
  wait "$pid" || fail=1
done

if ! run_asr; then
  fail=1
  log "FAIL ASR"
fi

echo "===== RESULTS $(date -Is) fail=$fail ====="
for f in \
  "$EVALD/_dnsmos.json" \
  "$EVALD/_nisqa.json" \
  "$EVALD/_utmos.json" \
  "$EVALD/urgent2026_spksim.json" \
  "$EVALD/wavlm_large_sim.json" \
  "$EVALD/urgent2026/urgent2026_metrics.json"
do
  if [[ -s "$f" ]]; then
    echo "---- $f ----"; cat "$f"; echo
  else
    echo "MISSING $f"
  fi
done

set_status "ENDED fail=$fail"
log "===== END $(date -Is) fail=$fail ====="
exit "$fail"
