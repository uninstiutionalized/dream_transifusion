#!/usr/bin/env bash
set -euo pipefail

# Run one Dream + SenSE CFM checkpoint over URGENT with four local NPUs.
# Each worker owns a disjoint file shard and writes to its own directory so
# manifests cannot overwrite one another.  The checkpoint files are copied to
# node-local /tmp before the workers start; this avoids four simultaneous NFS
# reads of multi-GB files.

if [[ $# -ne 5 ]]; then
  echo "usage: $0 DREAM_RUN_DIR DREAM_CHECKPOINT INPUT_DIR OUTPUT_DIR CFM_CHECKPOINT" >&2
  exit 2
fi

RUN_DIR=$1
DREAM_CHECKPOINT=$2
INPUT_DIR=$3
OUTPUT_DIR=$4
CFM_CHECKPOINT=$5

mkdir -p "$OUTPUT_DIR"
TMP_ROOT="$(mktemp -d /tmp/dream-cfm-eval.XXXXXX)"
cleanup() { rm -rf "$TMP_ROOT"; }
trap cleanup EXIT

LOCAL_DREAM="$TMP_ROOT/dream.pt"
LOCAL_CFM="$TMP_ROOT/cfm.pt"
# The decoder selects the checkpoint reader by suffix. Official SenSE weights
# use safetensors; keep that suffix when staging them on node-local storage.
if [[ "$CFM_CHECKPOINT" == *.safetensors ]]; then
  LOCAL_CFM="$TMP_ROOT/cfm.safetensors"
fi
cp "$DREAM_CHECKPOINT" "$LOCAL_DREAM"
cp "$CFM_CHECKPOINT" "$LOCAL_CFM"

declare -a pids=()
for shard in 0 1 2 3; do
  shard_dir="$OUTPUT_DIR/shard${shard}"
  mkdir -p "$shard_dir"
  python scripts/infer_batch.py \
    --run-dir "$RUN_DIR" \
    --checkpoint "$LOCAL_DREAM" \
    --input-dir "$INPUT_DIR" \
    --output-dir "$shard_dir" \
    --steps 2 \
    --sense-fm-ckpt "$LOCAL_CFM" \
    --sense-nfe-step 8 \
    --sense-cfg-strength 0.5 \
    --sense-cfg-null-mode token_and_noisy \
    --sense-seed 0 \
    --device "npu:${shard}" \
    --num-shards 4 \
    --shard-index "$shard" \
    >"$OUTPUT_DIR/shard${shard}.log" 2>&1 &
  pids[$shard]=$!
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

# Flatten the audio files for quality evaluation while retaining each shard's
# logs, manifests, and summaries for debugging and reproducibility.
for shard in 0 1 2 3; do
  find "$OUTPUT_DIR/shard${shard}" -maxdepth 1 -type f -name '*.wav' -exec cp -f {} "$OUTPUT_DIR/" \;
done
find "$OUTPUT_DIR"/shard* -maxdepth 1 -type f -name manifest.jsonl -print0 \
  | xargs -0 cat >"$OUTPUT_DIR/manifest.jsonl" || true

python - "$OUTPUT_DIR" "$RUN_DIR" "$DREAM_CHECKPOINT" "$CFM_CHECKPOINT" "$INPUT_DIR" <<'PY'
import json
import sys
from pathlib import Path

out, run_dir, dream, cfm, inp = sys.argv[1:]
rows = sorted(Path(out).glob("shard*/summary.json"))
processed = 0
failed = 0
for path in rows:
    try:
        data = json.loads(path.read_text())
    except Exception:
        continue
    processed += int(data.get("processed", 0))
    failed += int(data.get("failed", 0))
meta = {
    "run_dir": run_dir,
    "dream_checkpoint": dream,
    "cfm_checkpoint": cfm,
    "input_dir": inp,
    "output_dir": out,
    "dream_steps": 2,
    "cfm_nfe": 8,
    "cfg_strength": 0.5,
    "cfg_null_mode": "token_and_noisy",
    "seed": 0,
    "num_shards": 4,
    "processed": processed,
    "failed": failed,
    "shard_summaries": [str(p) for p in rows],
}
(Path(out) / "inference_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
PY

exit "$status"
