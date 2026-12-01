#!/usr/bin/env bash
set -euo pipefail

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  # VC commands normally source this before invoking the script; keeping the
  # guarded source here also makes direct container execution reproducible.
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

# Run the URGENT 2026 OWSM WER/CER/CAcc stage for one completed inference
# directory. Run this wrapper inside
# hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2; the
# no-reference metrics remain in the quality evaluation image.

WAV_DIR=${1:?usage: $0 WAV_DIR [EVAL_DIR]}
EVAL_DIR=${2:-$WAV_DIR/eval_ascend}
WORKDIR=${WORKDIR:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr}
URGENT_DATA_DIR=${URGENT_DATA_DIR:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/data/non_blind}
OWSM_MODEL=${OWSM_MODEL:-/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf}
ASR_DEVICE_LIST=${ASR_DEVICE_LIST:-0,1,2,3}
ASR_BEAM_SIZE=${ASR_BEAM_SIZE:-5}
ASR_RESUME=${ASR_RESUME:-1}
EXPECTED=${EXPECTED:-1023}

WAV_DIR=$(cd "$WAV_DIR" && pwd)
EVAL_DIR=$(mkdir -p "$EVAL_DIR" && cd "$EVAL_DIR" && pwd)
ASR_DIR="$EVAL_DIR/urgent2026"
mkdir -p "$ASR_DIR"
cd "$WORKDIR"

test -f "$URGENT_DATA_DIR/wav.scp" || {
  echo "missing official URGENT wav.scp: $URGENT_DATA_DIR/wav.scp" >&2
  exit 1
}
test -f "$URGENT_DATA_DIR/text" || { echo "missing text" >&2; exit 1; }
test -f "$URGENT_DATA_DIR/utt2lang" || { echo "missing utt2lang" >&2; exit 1; }

: >"$ASR_DIR/enhanced.scp"
count=0
missing=0
while read -r id _; do
  [[ -z "$id" ]] && continue
  path=""
  for suffix in wav flac mp3; do
    if [[ -f "$WAV_DIR/$id.$suffix" ]]; then
      path="$WAV_DIR/$id.$suffix"
      break
    fi
  done
  if [[ -z "$path" ]]; then
    echo "missing enhanced audio for $id in $WAV_DIR" >&2
    missing=$((missing + 1))
  else
    printf '%s %s\n' "$id" "$path" >>"$ASR_DIR/enhanced.scp"
    count=$((count + 1))
  fi
done <"$URGENT_DATA_DIR/wav.scp"
cp -f "$URGENT_DATA_DIR/text" "$ASR_DIR/text"
cp -f "$URGENT_DATA_DIR/utt2lang" "$ASR_DIR/utt2lang"
if [[ "$count" -ne "$EXPECTED" || "$missing" -ne 0 ]]; then
  echo "invalid ASR input: count=$count expected=$EXPECTED missing=$missing" >&2
  exit 1
fi

python -c 'import espnet; print("ESPnet", getattr(espnet, "__version__", "available"))'
IFS=',' read -r -a devices <<<"$ASR_DEVICE_LIST"
njob=${#devices[@]}
[[ "$njob" -gt 0 ]] || { echo "ASR_DEVICE_LIST is empty" >&2; exit 1; }

if [[ -s "$ASR_DIR/urgent2026_metrics.json" ]]; then
  echo "CAcc already exists: $ASR_DIR/urgent2026_metrics.json"
  exit 0
fi

pids=()
for idx in "${!devices[@]}"; do
  job=$((idx + 1))
  dev=${devices[$idx]}
  if [[ "$ASR_RESUME" == "0" ]]; then
    resume_args=()
  else
    resume_args=(--resume)
  fi
  (
    export ASCEND_DEVICE_ID="$dev"
    export TMPDIR="/tmp/dream-gsr-asr-${dev}"
    mkdir -p "$TMPDIR"
    python -m evaluation.urgent2026 transcribe \
      --enhanced-scp "$ASR_DIR/enhanced.scp" \
      --text "$ASR_DIR/text" \
      --utt2lang "$ASR_DIR/utt2lang" \
      --device npu \
      --model-tag "$OWSM_MODEL" \
      --beam-size "$ASR_BEAM_SIZE" \
      --cache "$ASR_DIR/transcripts.jsonl" \
      --num-splits "$njob" --job "$job" "${resume_args[@]}"
  ) >"$ASR_DIR/owsm_${job}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
[[ "$status" -eq 0 ]] || {
  echo "OWSM failed; inspect $ASR_DIR/owsm_*.log" >&2
  exit 1
}

caches=()
if [[ "$njob" -eq 1 ]]; then
  # The transcriber adds a numeric suffix only for multiple splits.
  caches+=("$ASR_DIR/transcripts.jsonl")
else
  for job in $(seq 1 "$njob"); do
    caches+=("$ASR_DIR/transcripts.${job}.jsonl")
  done
fi
python -m evaluation.urgent2026 score \
  --cache "${caches[@]}" --output-dir "$ASR_DIR"
python - "$ASR_DIR/urgent2026_metrics.json" <<'PY'
import json
import sys
metrics = json.loads(open(sys.argv[1], encoding="utf-8").read())
print("URGENT WER={WER:.4f} CER={CER:.4f} CAcc={CAcc:.4f}".format(**metrics))
PY
