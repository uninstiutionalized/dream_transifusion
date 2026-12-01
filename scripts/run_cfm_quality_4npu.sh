#!/usr/bin/env bash
set -euo pipefail

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

# Score the completed CFM/Dream URGENT outputs. One VC task owns four local
# NPUs; independent quality workers use NPU 0/1/2 and OWSM workers use all four
# local NPUs. DNSMOS uses the ONNX CANN provider (with CPU fallback inside
# ONNX Runtime), while UTMOS, NISQA, and OWSM use torch_npu. The OWSM stage is
# enabled by default, so every completed evaluation contains WER, CER, and
# CAcc in addition to the no-reference metrics.

ROOT=${1:?inference result root}
WORKDIR=${2:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr}
QUALITY_NAMES=${CFM_QUALITY_NAMES:-"emilia_mls_50k emilia_mls_70k emilia_mls_75000 sense_50k"}
URGENT_DATA_DIR=${URGENT_DATA_DIR:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/data/non_blind}
OWSM_MODEL=${OWSM_MODEL:-/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf}
ASR_DEVICE_LIST=${ASR_DEVICE_LIST:-0,1,2,3}
ASR_BEAM_SIZE=${ASR_BEAM_SIZE:-5}
ASR_RESUME=${ASR_RESUME:-1}
read -r -a METRIC_ROOTS <<<"$QUALITY_NAMES"

for name in "${METRIC_ROOTS[@]}"; do
  test -d "$ROOT/$name" || { echo "missing result directory: $ROOT/$name" >&2; exit 1; }
  test "$(find "$ROOT/$name" -maxdepth 1 -name 'fileid_*.wav' | wc -l)" -eq 1023 || {
    echo "incomplete result directory: $ROOT/$name" >&2
    exit 1
  }
  mkdir -p "$ROOT/$name/eval_ascend"
  # The inference job keeps per-shard WAVs for provenance and also copies a
  # flat set to the checkpoint root.  Metric scanners recurse into directories,
  # so expose only the flat 1023-file set to prevent double scoring.
  input="$ROOT/.quality_inputs/$name"
  rm -rf "$input"
  mkdir -p "$input"
  while IFS= read -r -d '' wav; do
    ln "$wav" "$input/$(basename "$wav")"
  done < <(find "$ROOT/$name" -maxdepth 1 -type f -name 'fileid_*.wav' -print0)
  test "$(find "$input" -maxdepth 1 -type f -name 'fileid_*.wav' | wc -l)" -eq 1023 || {
    echo "failed to prepare metric view: $input" >&2
    exit 1
  }
done

score_one() {
  local name=$1 dev=$2
  local wav="$ROOT/.quality_inputs/$name" evald="$ROOT/$name/eval_ascend"
  export ASCEND_DEVICE_ID="$dev"
  # DNSMOS is deliberately forced to the CPU ONNX EP.  The CANN EP in this
  # evaluation image can abort during teardown on this 1023-file workload.
  DNSMOS_BACKEND=onnx DNSMOS_FORCE_CPU=1 DNSMOS_ORT_INTRA_THREADS=1 DNSMOS_ORT_INTER_THREADS=1 \
    python - "$wav" "$evald" >"$ROOT/$name/eval_ascend/dnsmos.log" 2>&1 <<'PY'
import sys
from evaluation.dnsmos import calculate_dnsmos_score
wav, out = sys.argv[1:]
calculate_dnsmos_score(wav, csv_path=out + "/_dnsmos.csv", json_path=out + "/_dnsmos.json", workers=8)
PY

  python - "$wav" "$evald" "$dev" >"$ROOT/$name/eval_ascend/utmos.log" 2>&1 <<'PY'
import sys
from evaluation.utmos import calculate_utmos_score
wav, out, dev = sys.argv[1:]
calculate_utmos_score(
    wav, csv_path=out + "/_utmos.csv", json_path=out + "/_utmos.json",
    device=f"npu:{dev}", cache_dir="/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/evaluation/UTMOS_CACHE",
)
PY

  python - "$wav" "$evald" "$dev" >"$ROOT/$name/eval_ascend/nisqa.log" 2>&1 <<'PY'
import sys
from evaluation.nisqa import calculate_nisqa_score
wav, out, dev = sys.argv[1:]
calculate_nisqa_score(
    wav,
    nisqa_path="/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/evaluation/NISQA",
    model_path="/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/evaluation/NISQA/weights/nisqa.tar",
    csv_path=out + "/_nisqa.csv", json_path=out + "/_nisqa.json",
    device=f"npu:{dev}", batch_size=8, num_workers=0,
)
PY
}

prepare_asr_inputs() {
  local name=$1
  local evald="$ROOT/$name/eval_ascend"
  local asrd="$evald/urgent2026"
  local wav="$ROOT/.quality_inputs/$name"
  mkdir -p "$asrd"
  test -f "$URGENT_DATA_DIR/wav.scp" || {
    echo "missing official URGENT wav.scp: $URGENT_DATA_DIR/wav.scp" >&2
    return 1
  }
  : >"$asrd/enhanced.scp"
  local missing=0 count=0 id path
  while read -r id _; do
    [[ -z "$id" ]] && continue
    path=""
    for suffix in wav flac mp3; do
      if [[ -f "$wav/$id.$suffix" ]]; then
        path="$wav/$id.$suffix"
        break
      fi
    done
    if [[ -z "$path" ]]; then
      echo "missing enhanced audio for $id in $wav" >&2
      missing=$((missing + 1))
    else
      printf '%s %s\n' "$id" "$path" >>"$asrd/enhanced.scp"
      count=$((count + 1))
    fi
  done <"$URGENT_DATA_DIR/wav.scp"
  cp -f "$URGENT_DATA_DIR/text" "$asrd/text"
  cp -f "$URGENT_DATA_DIR/utt2lang" "$asrd/utt2lang"
  if [[ "$count" -ne 1023 || "$missing" -ne 0 ]]; then
    echo "invalid ASR input for $name: count=$count missing=$missing (expected 1023)" >&2
    return 1
  fi
}

run_asr() {
  local name=$1
  local evald="$ROOT/$name/eval_ascend"
  local asrd="$evald/urgent2026"
  if ! python -c 'import espnet' >/dev/null 2>&1; then
    echo "ESPnet is unavailable in this container; run scripts/run_urgent_asr_4npu.sh in hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2" >&2
    return 1
  fi
  prepare_asr_inputs "$name" || return 1
  if [[ -s "$asrd/urgent2026_metrics.json" ]]; then
    echo "SKIP OWSM WER/CER/CAcc $name"
    return 0
  fi

  IFS=',' read -r -a asr_devices <<<"$ASR_DEVICE_LIST"
  local njob=${#asr_devices[@]}
  [[ "$njob" -ge 1 ]] || { echo "ASR_DEVICE_LIST is empty" >&2; return 1; }
  local pids=() idx dev job cache
  for idx in "${!asr_devices[@]}"; do
    dev=${asr_devices[$idx]}
    job=$((idx + 1))
    cache="$asrd/transcripts.jsonl"
    echo "OWSM $name split=$job/$njob npu=$dev"
    (
      export ASCEND_DEVICE_ID="$dev"
      export TMPDIR="/tmp/dream-gsr-asr-${dev}"
      mkdir -p "$TMPDIR"
      if [[ "$ASR_RESUME" == "0" ]]; then
        resume_args=()
      else
        resume_args=(--resume)
      fi
      python -m evaluation.urgent2026 transcribe \
        --enhanced-scp "$asrd/enhanced.scp" \
        --text "$asrd/text" \
        --utt2lang "$asrd/utt2lang" \
        --device npu \
        --model-tag "$OWSM_MODEL" \
        --beam-size "$ASR_BEAM_SIZE" \
        --cache "$cache" \
        --num-splits "$njob" --job "$job" "${resume_args[@]}"
    ) >"$asrd/owsm_${job}.log" 2>&1 &
    pids+=("$!")
  done
  local status=0 pid
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  [[ "$status" -eq 0 ]] || {
    echo "OWSM transcription failed for $name; inspect $asrd/owsm_*.log" >&2
    return 1
  }
  local caches=()
  for job in $(seq 1 "$njob"); do
    caches+=("$asrd/transcripts.${job}.jsonl")
  done
  python -m evaluation.urgent2026 score \
    --cache "${caches[@]}" --output-dir "$asrd"
}

status=0
pids=()
for idx in "${!METRIC_ROOTS[@]}"; do
  score_one "${METRIC_ROOTS[$idx]}" "$idx" >"$ROOT/${METRIC_ROOTS[$idx]}/quality_worker.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done

# ASR/CAcc is a first-class part of the default evaluation. Run it after the
# quality workers so each local NPU is available to the four OWSM processes.
if [[ "${RUN_URGENT_ASR:-1}" != "0" ]]; then
  for name in "${METRIC_ROOTS[@]}"; do
    run_asr "$name" || status=1
  done
fi

python - "$ROOT" "${METRIC_ROOTS[@]}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
names = tuple(sys.argv[2:])
summary_path = root / "quality_summary.json"
try:
    summary = json.loads(summary_path.read_text())
except Exception:
    summary = {}
for name in names:
    d = root / name / "eval_ascend"
    item = {}
    for key, file in (("dnsmos", "_dnsmos.json"), ("utmos", "_utmos.json"), ("nisqa", "_nisqa.json")):
        path = d / file
        if path.is_file():
            try:
                item[key] = json.loads(path.read_text())
            except Exception as exc:
                item[key] = {"error": repr(exc)}
        else:
            item[key] = {"error": "missing"}
    asr_path = d / "urgent2026" / "urgent2026_metrics.json"
    if asr_path.is_file():
        try:
            item["urgent2026_asr"] = json.loads(asr_path.read_text())
        except Exception as exc:
            item["urgent2026_asr"] = {"error": repr(exc)}
    else:
        item["urgent2026_asr"] = {"error": "missing"}
    summary[name] = item
summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
PY
exit "$status"
