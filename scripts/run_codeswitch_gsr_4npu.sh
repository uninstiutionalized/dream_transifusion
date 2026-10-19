#!/usr/bin/env bash
set -euo pipefail

# Run Dream + SenSE CFM for a CodeSwitch manifest on four NPUs in one node.
# The current CFG null branch is token_only: S3 conditioning is dropped while
# the noisy Mel condition remains visible. Each worker writes a disjoint shard;
# the final directory is flattened for the ASR manifest.

if [[ $# -ne 5 ]]; then
  echo "usage: $0 DREAM_RUN_DIR DREAM_CHECKPOINT INPUT_DIR OUTPUT_DIR CFM_CHECKPOINT" >&2
  exit 2
fi

RUN_DIR=$1
DREAM_CHECKPOINT=$2
INPUT_DIR=$3
OUTPUT_DIR=$4
CFM_CHECKPOINT=$5
WORKDIR=${WORKDIR:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr}

test -d "$RUN_DIR" && test -f "$DREAM_CHECKPOINT" && test -d "$INPUT_DIR" && test -f "$CFM_CHECKPOINT"
mkdir -p "$OUTPUT_DIR"

TMP_ROOT="$(mktemp -d /tmp/codeswitch-gsr.XXXXXX)"
cleanup() { rm -rf "$TMP_ROOT"; }
trap cleanup EXIT

LOCAL_DREAM="$TMP_ROOT/dream.pt"
LOCAL_CFM="$TMP_ROOT/cfm.safetensors"
cp "$DREAM_CHECKPOINT" "$LOCAL_DREAM"
cp "$CFM_CHECKPOINT" "$LOCAL_CFM"

declare -a pids=()
for shard in 0 1 2 3; do
  shard_dir="$OUTPUT_DIR/shard${shard}"
  mkdir -p "$shard_dir"
  (
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    cd "$WORKDIR"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    python scripts/infer_batch.py \
      --run-dir "$RUN_DIR" \
      --checkpoint "$LOCAL_DREAM" \
      --input-dir "$INPUT_DIR" \
      --output-dir "$shard_dir" \
      --steps 2 \
      --sense-fm-ckpt "$LOCAL_CFM" \
      --sense-nfe-step 8 \
      --sense-cfg-strength 0.5 \
      --sense-cfg-null-mode token_only \
      --sense-seed 0 \
      --chunk-seconds 10 \
      --overlap-seconds 1 \
      --device "npu:${shard}" \
      --num-shards 4 \
      --shard-index "$shard" \
      --skip-existing
  ) >"$OUTPUT_DIR/shard${shard}.log" 2>&1 &
  pids[$shard]=$!
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done

for shard in 0 1 2 3; do
  find "$OUTPUT_DIR/shard${shard}" -maxdepth 1 -type f -name '*.wav' -exec cp -f {} "$OUTPUT_DIR/" \;
done
find "$OUTPUT_DIR"/shard* -maxdepth 1 -type f -name manifest.jsonl -print0 \
  | xargs -0 cat >"$OUTPUT_DIR/manifest.jsonl" || true

python - "$OUTPUT_DIR" "$RUN_DIR" "$DREAM_CHECKPOINT" "$CFM_CHECKPOINT" "$INPUT_DIR" "$status" <<'PY'
import json
import sys
from pathlib import Path

out, run_dir, dream, cfm, inp, status = sys.argv[1:]
rows = sorted(Path(out).glob("shard*/summary.json"))
processed = failed = 0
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
    "cfg_null_mode": "token_only",
    "seed": 42,
    "sense_seed": 0,
    "chunk_seconds": 10.0,
    "overlap_seconds": 1.0,
    "num_shards": 4,
    "processed": processed,
    "failed": failed,
    "status": int(status),
    "shard_summaries": [str(p) for p in rows],
}
(Path(out) / "inference_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
PY

exit "$status"
