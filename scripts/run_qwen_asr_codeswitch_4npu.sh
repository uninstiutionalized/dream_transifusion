#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 MANIFEST_DIR OUTPUT_DIR MODEL_DIR" >&2
  exit 2
fi

MANIFEST_DIR=$1
OUTPUT_DIR=$2
MODEL_DIR=$3
WORKDIR=${WORKDIR:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr}
USER_SITE=${USER_SITE:-/aistor/sjtu/hpc_stor01/home/chenguanyu/.local/lib/python3.10/site-packages}

test -f "$MANIFEST_DIR/wav.scp" && test -f "$MANIFEST_DIR/text" && test -f "$MANIFEST_DIR/utt2lang"
test -d "$MODEL_DIR"
mkdir -p "$OUTPUT_DIR"
count=$(wc -l < "$MANIFEST_DIR/wav.scp")
[[ "$count" -eq 1000 ]] || { echo "expected 1000 rows, got $count" >&2; exit 1; }

declare -a pids=()
for shard in 0 1 2 3; do
  (
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    cd "$WORKDIR"
    export PYTHONPATH="$USER_SITE:${PYTHONPATH:-}"
    export ASCEND_DEVICE_ID="$shard" QWEN_ASR_DEVICE="npu:0"
    export TMPDIR="/tmp/qwen-asr-codeswitch-${shard}"
    mkdir -p "$TMPDIR"
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    python scripts/qwen_asr_codeswitch_worker.py \
      "$MANIFEST_DIR" "$OUTPUT_DIR/transcripts.$((shard + 1)).jsonl" \
      "$MODEL_DIR" "$((shard + 1))" 4
  ) >"$OUTPUT_DIR/qwen_asr_$((shard + 1)).log" 2>&1 &
  pids[$shard]=$!
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if [[ "$status" -ne 0 ]]; then
  echo "Qwen ASR failed; inspect $OUTPUT_DIR/qwen_asr_*.log" >&2
  exit "$status"
fi

python - "$OUTPUT_DIR" "$MODEL_DIR" "$count" <<'PY'
import json
import sys
from pathlib import Path
out, model, count = sys.argv[1:]
paths = sorted(Path(out).glob("transcripts.[1-4].jsonl"))
rows = sum(sum(1 for line in path.open(encoding="utf-8") if line.strip()) for path in paths)
meta = {
    "model": model,
    "backend": "qwen-asr-transformers",
    "language": "auto",
    "num_shards": 4,
    "num_utterances": rows,
    "expected_utterances": int(count),
}
(Path(out) / "inference_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
if rows != int(count):
    raise SystemExit(f"expected {count} transcript rows, got {rows}")
PY
