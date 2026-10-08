#!/usr/bin/env bash
# Evaluate every urgent2026 inference wav/ under runs/ with DNSMOS, NISQA,
# UTMOS, and OWSM WER/CER/CAcc. Writes sibling eval/. Uses 8 GPUs.
# Safe to re-run: completed metrics are skipped.
set -u
set -o pipefail

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
RUNS="$WORKDIR/runs"
DATA=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/data/non_blind
IMG_Q=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:v1.3
IMG_ASR=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:espnet
MODEL="/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf"
LOG="$RUNS/_eval_urgent2026_batch.log"
STATUS="$RUNS/_eval_urgent2026_batch.status"
PIDFILE="$RUNS/_eval_urgent2026_batch.pid"
LOCK="$RUNS/_eval_urgent2026_batch.lock"
SUMMARY="$RUNS/_eval_urgent2026_summary.txt"
EXPECTED=1023
NJOB=8

mkdir -p "$RUNS"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another eval_all_urgent2026_runs.sh instance holds $LOCK" >&2
  exit 1
fi

echo $$ >"$PIDFILE"
exec > >(tee -a "$LOG") 2>&1
echo "===== START $(date -Is) pid=$$ host=$(hostname) ====="
echo "log=$LOG"
nvidia-smi --query-gpu=index,name,memory.free --format=csv || true

log() { echo "[$(date -Is)] $*"; }
set_status() { printf '%s\t%s\n' "$(date -Is)" "$*" >"$STATUS"; }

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

prepare_asr_inputs() {
  local wav=$1 asrd=$2
  mkdir -p "$asrd"
  cp -f "$DATA/text" "$asrd/text"
  cp -f "$DATA/utt2lang" "$asrd/utt2lang"
  awk -v d="$wav" '{printf "%s %s/%s.wav\n", $1, d, $1}' "$DATA/wav.scp" >"$asrd/enhanced.scp"
  local missing=0 n=0
  while read -r _id path; do
    n=$((n + 1))
    if [[ ! -f "$path" ]]; then
      log "MISSING $path"
      missing=$((missing + 1))
    fi
  done <"$asrd/enhanced.scp"
  if [[ "$n" -ne "$EXPECTED" || "$missing" -ne 0 ]]; then
    log "ASR inputs invalid n=$n expected=$EXPECTED missing=$missing"
    return 1
  fi
}

run_asr() {
  local wav=$1 evald=$2
  local asrd="$evald/urgent2026"
  prepare_asr_inputs "$wav" "$asrd" || return 1

  local pids=() gpu job
  for gpu in $(seq 0 $((NJOB - 1))); do
    job=$((gpu + 1))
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

  docker run --rm -w "$WORKDIR" "$IMG_ASR" \
    python -m evaluation.urgent2026 score \
      --cache "$asrd"/transcripts.{1,2,3,4,5,6,7,8}.jsonl \
      --output-dir "$asrd"
}

metric_done() {
  local path=$1
  [[ -s "$path" ]]
}

eval_one() {
  local wav=$1
  local evald
  evald="$(dirname "$wav")/eval"
  mkdir -p "$evald"
  local rel="${wav#"$RUNS"/}"
  log "BEGIN $rel"
  set_status "RUNNING $rel"

  local qfail=0
  local pids=() gpu_slot=0

  if metric_done "$evald/_dnsmos.json"; then
    log "SKIP DNSMOS $rel"
  else
    log "DNSMOS gpu=$gpu_slot $rel"
    run_dnsmos "$wav" "$evald" "$gpu_slot" &
    pids+=("$!")
    gpu_slot=$((gpu_slot + 1))
  fi
  if metric_done "$evald/_nisqa.json"; then
    log "SKIP NISQA $rel"
  else
    log "NISQA gpu=$gpu_slot $rel"
    run_nisqa "$wav" "$evald" "$gpu_slot" &
    pids+=("$!")
    gpu_slot=$((gpu_slot + 1))
  fi
  if metric_done "$evald/_utmos.json"; then
    log "SKIP UTMOS $rel"
  else
    log "UTMOS gpu=$gpu_slot $rel"
    run_utmos "$wav" "$evald" "$gpu_slot" &
    pids+=("$!")
    gpu_slot=$((gpu_slot + 1))
  fi

  local pid
  if ((${#pids[@]} > 0)); then
    for pid in "${pids[@]}"; do
      if ! wait "$pid"; then
        qfail=1
      fi
    done
  fi
  if [[ "$qfail" -ne 0 ]]; then
    log "FAIL quality $rel"
    return 1
  fi

  if metric_done "$evald/urgent2026/urgent2026_metrics.json"; then
    log "SKIP ASR $rel"
  else
    log "ASR $rel"
    if ! run_asr "$wav" "$evald"; then
      log "FAIL ASR $rel"
      return 1
    fi
  fi
  log "OK $rel"
  return 0
}

mapfile -t WAV_DIRS < <(
  find "$RUNS" -type d -name wav | grep '/urgent2026' | sort
)

log "found ${#WAV_DIRS[@]} urgent2026 wav dirs"
ok=0 skip=0 fail=0
failed_dirs=()

for wav in "${WAV_DIRS[@]}"; do
  evald="$(dirname "$wav")/eval"
  nwav=$(find "$wav" -maxdepth 1 \( -name '*.wav' -o -name '*.flac' \) | wc -l)
  if [[ "$nwav" -lt 1 ]]; then
    log "SKIP empty $wav"
    skip=$((skip + 1))
    continue
  fi
  if metric_done "$evald/_dnsmos.json" \
    && metric_done "$evald/_nisqa.json" \
    && metric_done "$evald/_utmos.json" \
    && metric_done "$evald/urgent2026/urgent2026_metrics.json"; then
    log "SKIP complete ${wav#"$RUNS"/}"
    skip=$((skip + 1))
    ok=$((ok + 1))
    continue
  fi
  if eval_one "$wav"; then
    ok=$((ok + 1))
  else
    fail=$((fail + 1))
    failed_dirs+=("${wav#"$RUNS"/}")
  fi
done

{
  echo "===== SUMMARY $(date -Is) ok=$ok fail=$fail skipped_or_done_included_in_ok ====="
  python3 - <<'PY'
import json
from pathlib import Path

root = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs")
rows = []
for wav in sorted(p for p in root.rglob("wav") if p.is_dir() and "urgent2026" in str(p)):
    ev = wav.parent / "eval"
    rel = str(wav.relative_to(root))
    rec = {"path": rel}

    def load(p):
        try:
            return json.loads(p.read_text())
        except Exception:
            return None

    rec["dnsmos"] = load(ev / "_dnsmos.json")
    rec["nisqa"] = load(ev / "_nisqa.json")
    rec["utmos"] = load(ev / "_utmos.json")
    rec["asr"] = load(ev / "urgent2026" / "urgent2026_metrics.json")
    rows.append(rec)

print(f"{'SIG':>6} {'BAK':>6} {'OVRL':>6} {'P808':>6} {'NISQA':>6} {'UTMOS':>6} {'WER':>7} {'CER':>7} {'CAcc':>7}  path")
for rec in rows:
    d = rec["dnsmos"] or {}
    n = rec["nisqa"] or {}
    u = rec["utmos"] or {}
    a = rec["asr"] or {}
    def fmt(v, w, nd=3):
        if v is None:
            return f"{'-':>{w}}"
        return f"{float(v):{w}.{nd}f}"
    print(
        f"{fmt(d.get('SIG'),6)} {fmt(d.get('BAK'),6)} {fmt(d.get('OVRL'),6)} {fmt(d.get('P808'),6)} "
        f"{fmt(n.get('NISQA_MOS'),6)} {fmt(u.get('UTMOS'),6)} "
        f"{fmt(a.get('WER'),7,4)} {fmt(a.get('CER'),7,4)} {fmt(a.get('CAcc'),7,4)}  {rec['path']}"
    )
PY
} | tee "$SUMMARY"

if ((${#failed_dirs[@]})); then
  log "failed dirs:"
  printf '  %s\n' "${failed_dirs[@]}"
fi
log "===== END $(date -Is) ok=$ok fail=$fail ====="
set_status "ENDED ok=$ok fail=$fail"
exit "$fail"
