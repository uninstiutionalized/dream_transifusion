#!/usr/bin/env bash
# Evaluate every urgent2026_simulation_non_blind dir under SenSE/ckpts with
# DNSMOS, NISQA, UTMOS, RawNet3 SpkSim, and WavLM SpkSim. Writes sibling eval/.
# Uses currently idle GPUs. Safe to re-run: completed JSON summaries are skipped.
set -u
set -o pipefail

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
CKPT=/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE
REF_ROOT=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label
SPK1="$REF_ROOT/data/non_blind/spk1.scp"
WAV_SCP="$REF_ROOT/data/non_blind/wav.scp"
IMG_Q=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:v1.3
IMG_ASR=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:espnet
WAVLM_SH="$WORKDIR/evaluation/speaker_sim_wavlm.sh"
LOG="$CKPT/_eval_urgent2026.log"
STATUS="$CKPT/_eval_urgent2026.status"
PIDFILE="$CKPT/_eval_urgent2026.pid"
LOCK="$CKPT/_eval_urgent2026.lock"
SUMMARY="$CKPT/_eval_urgent2026_summary.txt"
JOBQUEUE="$CKPT/_eval_urgent2026.jobs"
FAILFILE="$CKPT/_eval_urgent2026.fail"
EXPECTED=1023

mkdir -p "$CKPT"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another eval_sense_ckpt_urgent2026.sh instance holds $LOCK" >&2
  exit 1
fi

echo $$ >"$PIDFILE"
exec > >(tee -a "$LOG") 2>&1
echo "===== START $(date -Is) pid=$$ host=$(hostname) ====="
echo "log=$LOG"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv || true

log() { echo "[$(date -Is)] $*"; }
set_status() { printf '%s\t%s\n' "$(date -Is)" "$*" >"$STATUS"; }

metric_done() {
  [[ -s "$1" ]]
}

# Old DNSMOS dumps omitted P808 and averaged in the CSV Average row.
dnsmos_done() {
  local path=$1
  [[ -s "$path" ]] || return 1
  grep -q '"P808"' "$path"
}

list_idle_gpus() {
  nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits \
    | awk -F',' '{
        gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3);
        if ($2 + 0 < 15 && $3 + 0 > 20000) print $1
      }'
}

mapfile -t GPU_IDS < <(list_idle_gpus)
NJOB=${#GPU_IDS[@]}
if [[ "$NJOB" -lt 1 ]]; then
  log "no idle GPUs (util<15% and free>20GB)"
  exit 1
fi
log "idle GPUs: ${GPU_IDS[*]} (n=$NJOB)"

quality_docker() {
  local gpu=$1
  shift
  docker run --rm --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 -w "$WORKDIR" "$IMG_Q" "$@"
}

run_dnsmos() {
  local wav=$1 evald=$2 gpu=$3
  docker run --rm -i --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 \
    -e DNSMOS_WORKERS="${DNSMOS_WORKERS:-1}" -e DNSMOS_ORT_INTRA_THREADS=1 -e DNSMOS_ORT_INTER_THREADS=1 \
    -w "$WORKDIR" "$IMG_Q" python - <<PY
import os
from evaluation.dnsmos import DEFAULT_DNSMOS_PATH, calculate_dnsmos_score
summary = calculate_dnsmos_score(
    r"${wav}",
    dnsmos_path=DEFAULT_DNSMOS_PATH,
    csv_path=r"${evald}/_dnsmos.csv",
    json_path=r"${evald}/_dnsmos.json",
    workers=int(os.environ.get("DNSMOS_WORKERS", "1")),
)
print("DNSMOS", summary, flush=True)
PY
}

run_nisqa() {
  local wav=$1 evald=$2 gpu=$3
  quality_docker "$gpu" python -m evaluation.nisqa \
    -t "$wav" --device cuda --batch-size 16 --output-dir "$evald"
}

run_utmos() {
  local wav=$1 evald=$2 gpu=$3
  quality_docker "$gpu" python -m evaluation.utmos \
    -t "$wav" --device cuda --output-dir "$evald" \
    --cache-dir "$WORKDIR/evaluation/UTMOS_CACHE"
}

prepare_spksim_inputs() {
  local wav=$1 evald=$2
  mkdir -p "$evald"
  awk -v d="$wav" '{printf "%s %s/%s.wav\n", $1, d, $1}' "$WAV_SCP" >"$evald/enhanced.scp"
  awk -v root="$REF_ROOT" '{printf "%s %s/%s\n", $1, root, $2}' "$SPK1" >"$evald/reference_clean.scp"
  local missing=0 n=0
  while read -r _id path; do
    n=$((n + 1))
    if [[ ! -f "$path" ]]; then
      log "MISSING $path"
      missing=$((missing + 1))
    fi
  done <"$evald/enhanced.scp"
  if [[ "$n" -ne "$EXPECTED" || "$missing" -ne 0 ]]; then
    log "enhanced.scp invalid n=$n expected=$EXPECTED missing=$missing"
    return 1
  fi
}

run_rawnet3() {
  local evald=$1 gpu=$2
  docker run --rm --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 -w "$WORKDIR" "$IMG_ASR" \
    python -m evaluation.urgent2026_spksim \
      --ref-scp "$evald/reference_clean.scp" \
      --enhanced-scp "$evald/enhanced.scp" \
      --model-tag /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/voxcelebs12_rawnet3 \
      --device cuda \
      --output-dir "$evald"
}

run_wavlm() {
  local wav=$1 evald=$2 gpu=$3
  bash "$WAVLM_SH" \
    --ref-scp "$SPK1" \
    --ref-root "$REF_ROOT" \
    --enhanced-dir "$wav" \
    --output-dir "$evald" \
    --gpu "$gpu"
}

record_fail() {
  {
    flock 7
    echo "$1" >>"$FAILFILE"
  } 7>>"${FAILFILE}.lock"
}

run_job() {
  local metric=$1 wav=$2 gpu=$3
  local evald rel
  evald="$wav/eval"
  rel="${wav#"$CKPT"/}"
  mkdir -p "$evald"
  log "$metric gpu=$gpu $rel"
  set_status "RUNNING $metric gpu=$gpu $rel"
  case "$metric" in
    dnsmos)
      if dnsmos_done "$evald/_dnsmos.json"; then
        log "SKIP DNSMOS $rel"
        return 0
      fi
      run_dnsmos "$wav" "$evald" "$gpu"
      ;;
    nisqa)
      if metric_done "$evald/_nisqa.json"; then
        log "SKIP NISQA $rel"
        return 0
      fi
      run_nisqa "$wav" "$evald" "$gpu"
      ;;
    utmos)
      if metric_done "$evald/_utmos.json"; then
        log "SKIP UTMOS $rel"
        return 0
      fi
      run_utmos "$wav" "$evald" "$gpu"
      ;;
    rawnet3)
      if metric_done "$evald/urgent2026_spksim.json"; then
        log "SKIP RawNet3 $rel"
        return 0
      fi
      if ! prepare_spksim_inputs "$wav" "$evald"; then
        return 1
      fi
      run_rawnet3 "$evald" "$gpu"
      ;;
    wavlm)
      if metric_done "$evald/wavlm_large_sim.json"; then
        log "SKIP WavLM $rel"
        return 0
      fi
      run_wavlm "$wav" "$evald" "$gpu"
      ;;
    *)
      log "unknown metric $metric"
      return 1
      ;;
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
  local gpu=$1 line metric wav
  while true; do
    line=$(take_job)
    if [[ -z "$line" ]]; then
      break
    fi
    metric=${line%%$'\t'*}
    wav=${line#*$'\t'}
    if ! run_job "$metric" "$wav" "$gpu"; then
      log "FAIL $metric ${wav#"$CKPT"/}"
      record_fail "$metric ${wav#"$CKPT"/}"
    else
      log "OK $metric ${wav#"$CKPT"/}"
    fi
  done
  log "worker gpu=$gpu idle"
}

mapfile -t WAV_DIRS < <(
  find "$CKPT" -type d -name urgent2026_simulation_non_blind | sort
)

log "found ${#WAV_DIRS[@]} urgent2026 dirs"
: >"$FAILFILE"
: >"$JOBQUEUE"

pending=0
skipped_empty=0
for wav in "${WAV_DIRS[@]}"; do
  nwav=$(find "$wav" -maxdepth 1 \( -name '*.wav' -o -name '*.flac' \) | wc -l)
  if [[ "$nwav" -lt 1 ]]; then
    log "SKIP empty $wav"
    skipped_empty=$((skipped_empty + 1))
    continue
  fi
  evald="$wav/eval"
  mkdir -p "$evald"
  for metric in dnsmos nisqa utmos rawnet3 wavlm; do
    case "$metric" in
      dnsmos)
        if dnsmos_done "$evald/_dnsmos.json"; then
          log "SKIP queued $metric ${wav#"$CKPT"/}"
          continue
        fi
        ;;
      nisqa) done_path="$evald/_nisqa.json" ;;
      utmos) done_path="$evald/_utmos.json" ;;
      rawnet3) done_path="$evald/urgent2026_spksim.json" ;;
      wavlm) done_path="$evald/wavlm_large_sim.json" ;;
    esac
    if [[ "$metric" != dnsmos ]] && metric_done "$done_path"; then
      log "SKIP queued $metric ${wav#"$CKPT"/}"
      continue
    fi
    printf '%s\t%s\n' "$metric" "$wav" >>"$JOBQUEUE"
    pending=$((pending + 1))
  done
done

log "queue pending=$pending skip_empty=$skipped_empty njobs=$NJOB"
set_status "QUEUED pending=$pending gpus=${GPU_IDS[*]}"

if [[ "$pending" -eq 0 ]]; then
  log "nothing to do"
else
  workers=()
  for gpu in "${GPU_IDS[@]}"; do
    gpu_worker "$gpu" &
    workers+=("$!")
  done
  for pid in "${workers[@]}"; do
    wait "$pid"
  done
fi

fail=0
if [[ -s "$FAILFILE" ]]; then
  fail=$(grep -c . "$FAILFILE" || true)
fi

{
  echo "===== SUMMARY $(date -Is) fail=$fail pending_at_start=$pending ====="
  docker run --rm -i -w "$WORKDIR" "$IMG_Q" python - <<'PY'
import json
from pathlib import Path

root = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE")
print(
    f"{'SIG':>6} {'BAK':>6} {'OVRL':>6} {'NISQA':>6} {'UTMOS':>6} "
    f"{'RawNet3':>8} {'WavLM':>8}  path"
)

def load(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None

def fmt(v, w, nd=3):
    if v is None:
        return f"{'-':>{w}}"
    return f"{float(v):{w}.{nd}f}"

for wav in sorted(p for p in root.rglob("urgent2026_simulation_non_blind") if p.is_dir()):
    ev = wav / "eval"
    rel = str(wav.relative_to(root))
    d = load(ev / "_dnsmos.json") or load(wav / "_dnsmos.json") or {}
    n = load(ev / "_nisqa.json") or {}
    u = load(ev / "_utmos.json") or {}
    raw = load(ev / "urgent2026_spksim.json") or {}
    wavlm = load(ev / "wavlm_large_sim.json") or {}
    print(
        f"{fmt(d.get('SIG'),6)} {fmt(d.get('BAK'),6)} {fmt(d.get('OVRL'),6)} "
        f"{fmt(n.get('NISQA_MOS'),6)} {fmt(u.get('UTMOS'),6)} "
        f"{fmt(raw.get('SpkSim'),8,4)} {fmt(wavlm.get('WavLM_SpkSim'),8,4)}  {rel}"
    )
PY
  if [[ -s "$FAILFILE" ]]; then
    echo "failed jobs:"
    cat "$FAILFILE"
  fi
} | tee "$SUMMARY"

log "===== END $(date -Is) fail=$fail ====="
set_status "ENDED fail=$fail"
exit "$fail"
