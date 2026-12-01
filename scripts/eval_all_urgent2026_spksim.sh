#!/usr/bin/env bash
# Score RawNet3 SpkSim and WavLM-large SpkSim for every urgent2026 wav/
# under runs/. Writes sibling eval/. Uses 8 GPUs. Safe to re-run: completed
# JSON summaries are skipped.
set -u
set -o pipefail

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
RUNS="$WORKDIR/runs"
REF_ROOT=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label
SPK1="$REF_ROOT/data/non_blind/spk1.scp"
IMG_ASR=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:espnet
WAVLM_SH="$WORKDIR/evaluation/speaker_sim_wavlm.sh"
LOG="$RUNS/_eval_urgent2026_spksim.log"
STATUS="$RUNS/_eval_urgent2026_spksim.status"
PIDFILE="$RUNS/_eval_urgent2026_spksim.pid"
LOCK="$RUNS/_eval_urgent2026_spksim.lock"
SUMMARY="$RUNS/_eval_urgent2026_spksim_summary.txt"
JOBQUEUE="$RUNS/_eval_urgent2026_spksim.jobs"
FAILFILE="$RUNS/_eval_urgent2026_spksim.fail"
EXPECTED=1023
NJOB=8

mkdir -p "$RUNS"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another eval_all_urgent2026_spksim.sh instance holds $LOCK" >&2
  exit 1
fi

echo $$ >"$PIDFILE"
exec > >(tee -a "$LOG") 2>&1
echo "===== START $(date -Is) pid=$$ host=$(hostname) ====="
echo "log=$LOG"
nvidia-smi --query-gpu=index,name,memory.free --format=csv || true

log() { echo "[$(date -Is)] $*"; }
set_status() { printf '%s\t%s\n' "$(date -Is)" "$*" >"$STATUS"; }

metric_done() {
  local path=$1
  [[ -s "$path" ]]
}

prepare_spksim_inputs() {
  local wav=$1 evald=$2
  mkdir -p "$evald"
  if [[ -s "$evald/urgent2026/enhanced.scp" ]]; then
    cp -f "$evald/urgent2026/enhanced.scp" "$evald/enhanced.scp"
  else
    awk -v d="$wav" '{printf "%s %s/%s.wav\n", $1, d, $1}' \
      "$REF_ROOT/data/non_blind/wav.scp" >"$evald/enhanced.scp"
  fi
  awk -v root="$REF_ROOT" '{printf "%s %s/%s\n", $1, root, $2}' \
    "$SPK1" >"$evald/reference_clean.scp"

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
  n=0
  missing=0
  while read -r _id path; do
    n=$((n + 1))
    if [[ ! -f "$path" ]]; then
      log "MISSING $path"
      missing=$((missing + 1))
    fi
  done <"$evald/reference_clean.scp"
  if [[ "$n" -ne "$EXPECTED" || "$missing" -ne 0 ]]; then
    log "reference_clean.scp invalid n=$n expected=$EXPECTED missing=$missing"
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
  local evald=$1 gpu=$2
  bash "$WAVLM_SH" \
    --ref-scp "$SPK1" \
    --ref-root "$REF_ROOT" \
    --enhanced-scp "$evald/enhanced.scp" \
    --output-dir "$evald" \
    --gpu "$gpu"
}

eval_one() {
  local wav=$1 gpu=$2
  local evald rel
  evald="$(dirname "$wav")/eval"
  rel="${wav#"$RUNS"/}"
  log "BEGIN gpu=$gpu $rel"
  set_status "RUNNING gpu=$gpu $rel"

  if ! prepare_spksim_inputs "$wav" "$evald"; then
    log "FAIL prepare $rel"
    return 1
  fi

  if metric_done "$evald/urgent2026_spksim.json"; then
    log "SKIP RawNet3 $rel"
  else
    log "RawNet3 gpu=$gpu $rel"
    if ! run_rawnet3 "$evald" "$gpu"; then
      log "FAIL RawNet3 $rel"
      return 1
    fi
  fi

  if metric_done "$evald/wavlm_large_sim.json"; then
    log "SKIP WavLM $rel"
  else
    log "WavLM gpu=$gpu $rel"
    if ! run_wavlm "$evald" "$gpu"; then
      log "FAIL WavLM $rel"
      return 1
    fi
  fi

  log "OK gpu=$gpu $rel"
  return 0
}

take_job() {
  local wav=""
  {
    flock 8
    if [[ -s "$JOBQUEUE" ]]; then
      wav=$(head -n1 "$JOBQUEUE")
      tail -n +2 "$JOBQUEUE" >"${JOBQUEUE}.tmp"
      mv "${JOBQUEUE}.tmp" "$JOBQUEUE"
    fi
  } 8>>"${JOBQUEUE}.lock"
  printf '%s' "$wav"
}

gpu_worker() {
  local gpu=$1 wav
  while true; do
    wav=$(take_job)
    if [[ -z "$wav" ]]; then
      break
    fi
    if ! eval_one "$wav" "$gpu"; then
      echo "${wav#"$RUNS"/}" >>"$FAILFILE"
    fi
  done
  log "worker gpu=$gpu idle"
}

mapfile -t WAV_DIRS < <(
  find "$RUNS" -type d -name wav | grep '/urgent2026' | sort
)

log "found ${#WAV_DIRS[@]} urgent2026 wav dirs"
: >"$FAILFILE"
: >"$JOBQUEUE"

pending=0
skipped_complete=0
skipped_empty=0
for wav in "${WAV_DIRS[@]}"; do
  evald="$(dirname "$wav")/eval"
  nwav=$(find "$wav" -maxdepth 1 \( -name '*.wav' -o -name '*.flac' \) | wc -l)
  if [[ "$nwav" -lt 1 ]]; then
    log "SKIP empty $wav"
    skipped_empty=$((skipped_empty + 1))
    continue
  fi
  if metric_done "$evald/urgent2026_spksim.json" \
    && metric_done "$evald/wavlm_large_sim.json"; then
    log "SKIP complete ${wav#"$RUNS"/}"
    skipped_complete=$((skipped_complete + 1))
    continue
  fi
  printf '%s\n' "$wav" >>"$JOBQUEUE"
  pending=$((pending + 1))
done

log "queue pending=$pending skip_complete=$skipped_complete skip_empty=$skipped_empty njobs=$NJOB"
set_status "QUEUED pending=$pending"

workers=()
for gpu in $(seq 0 $((NJOB - 1))); do
  gpu_worker "$gpu" &
  workers+=("$!")
done
for pid in "${workers[@]}"; do
  wait "$pid"
done

fail=0
if [[ -s "$FAILFILE" ]]; then
  fail=$(grep -c . "$FAILFILE" || true)
fi
ok=$((skipped_complete + pending - fail))

{
  echo "===== SUMMARY $(date -Is) ok=$ok fail=$fail pending_at_start=$pending skip_complete=$skipped_complete ====="
  docker run --rm -i -w "$WORKDIR" docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:v1.3 python - <<'PY'
import json
from pathlib import Path

root = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs")
print(f"{'RawNet3':>8} {'WavLM':>8}  path")
for wav in sorted(p for p in root.rglob("wav") if p.is_dir() and "urgent2026" in str(p)):
    ev = wav.parent / "eval"
    rel = str(wav.relative_to(root))

    def load(path):
        try:
            return json.loads(path.read_text())
        except Exception:
            return None

    raw = load(ev / "urgent2026_spksim.json") or {}
    wavlm = load(ev / "wavlm_large_sim.json") or {}

    def fmt(v):
        if v is None:
            return f"{'-':>8}"
        return f"{float(v):8.4f}"

    print(f"{fmt(raw.get('SpkSim'))} {fmt(wavlm.get('WavLM_SpkSim'))}  {rel}")
PY
  if [[ -s "$FAILFILE" ]]; then
    echo "failed dirs:"
    cat "$FAILFILE"
  fi
} | tee "$SUMMARY"

log "===== END $(date -Is) ok=$ok fail=$fail ====="
set_status "ENDED ok=$ok fail=$fail"
exit "$fail"
