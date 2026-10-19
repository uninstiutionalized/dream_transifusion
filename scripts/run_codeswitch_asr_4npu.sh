#!/usr/bin/env bash
set -euo pipefail

# OWSM ASR for one CodeSwitch manifest. The manifest must contain
# wav.scp/text/utt2lang with the same utterance IDs. Four local NPUs split the
# ordered manifest into four contiguous jobs, then score jointly.

if [[ $# -ne 2 ]]; then
  echo "usage: $0 MANIFEST_DIR OUTPUT_DIR" >&2
  exit 2
fi

MANIFEST_DIR=$1
OUTPUT_DIR=$2
WORKDIR=${WORKDIR:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr}
OWSM_MODEL=${OWSM_MODEL:-/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf}
BEAM_SIZE=${ASR_BEAM_SIZE:-5}

test -f "$MANIFEST_DIR/wav.scp" && test -f "$MANIFEST_DIR/text" && test -f "$MANIFEST_DIR/utt2lang"
mkdir -p "$OUTPUT_DIR"
count=$(wc -l < "$MANIFEST_DIR/wav.scp")
[[ "$count" -gt 0 ]] || { echo "empty wav.scp" >&2; exit 1; }
[[ $(wc -l < "$MANIFEST_DIR/text") -eq "$count" ]] || { echo "text count mismatch" >&2; exit 1; }
[[ $(wc -l < "$MANIFEST_DIR/utt2lang") -eq "$count" ]] || { echo "utt2lang count mismatch" >&2; exit 1; }

declare -a pids=()
for shard in 0 1 2 3; do
  (
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    cd "$WORKDIR"
    export ASCEND_DEVICE_ID="$shard"
    export TMPDIR="/tmp/codeswitch-asr-${shard}"
    mkdir -p "$TMPDIR"
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    python -m evaluation.urgent2026 transcribe \
      --enhanced-scp "$MANIFEST_DIR/wav.scp" \
      --text "$MANIFEST_DIR/text" \
      --utt2lang "$MANIFEST_DIR/utt2lang" \
      --device npu \
      --model-tag "$OWSM_MODEL" \
      --beam-size "$BEAM_SIZE" \
      --cache "$OUTPUT_DIR/transcripts.jsonl" \
      --num-splits 4 \
      --job "$((shard + 1))"
  ) >"$OUTPUT_DIR/owsm_$((shard + 1)).log" 2>&1 &
  pids[$shard]=$!
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if [[ "$status" -ne 0 ]]; then
  echo "OWSM failed; inspect $OUTPUT_DIR/owsm_*.log" >&2
  exit "$status"
fi

python -m evaluation.urgent2026 score \
  --cache "$OUTPUT_DIR/transcripts.1.jsonl" "$OUTPUT_DIR/transcripts.2.jsonl" \
          "$OUTPUT_DIR/transcripts.3.jsonl" "$OUTPUT_DIR/transcripts.4.jsonl" \
  --output-dir "$OUTPUT_DIR"
python - "$OUTPUT_DIR/urgent2026_metrics.json" <<'PY'
import json
import sys
metrics = json.loads(open(sys.argv[1], encoding="utf-8").read())
print("OWSM WER={WER:.4f} CER={CER:.4f} CAcc={CAcc:.4f}".format(**metrics), flush=True)
PY
