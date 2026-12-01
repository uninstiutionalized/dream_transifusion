#!/usr/bin/env bash
set -euo pipefail

# Full URGENT nonblind inference for one Transfusion checkpoint on one node.
# VC allocates four NPUs to this single task; each local worker handles one
# disjoint file shard. The output root is flattened for quality evaluation.

if [[ $# -ne 3 ]]; then
  echo "usage: $0 CHECKPOINT INPUT_DIR OUTPUT_DIR" >&2
  exit 2
fi

CHECKPOINT=$1
INPUT_DIR=$2
OUTPUT_DIR=$3
WORKDIR=${WORKDIR:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr}
VOCODER_PATH=${VOCODER_PATH:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x}

test -f "$CHECKPOINT"
test -d "$INPUT_DIR"
mkdir -p "$OUTPUT_DIR"
if [[ -e "$OUTPUT_DIR/inference_meta.json" ]]; then
  echo "refusing to overwrite completed output: $OUTPUT_DIR" >&2
  exit 3
fi

TMP_ROOT="$(mktemp -d /tmp/transfusion-urgent.XXXXXX)"
cleanup() { rm -rf "$TMP_ROOT"; }
trap cleanup EXIT
LOCAL_CKPT="$TMP_ROOT/model.pt"
cp "$CHECKPOINT" "$LOCAL_CKPT"

python - "$INPUT_DIR" "$TMP_ROOT/input" <<'PY'
import os, sys
from pathlib import Path
src, root = Path(sys.argv[1]), Path(sys.argv[2])
root.mkdir(parents=True, exist_ok=True)
files = sorted(p for p in src.rglob('*') if p.suffix.lower() in {'.wav', '.flac', '.ogg'})
if len(files) != 1023:
    raise SystemExit(f'expected 1023 URGENT files, found {len(files)}')
for i, path in enumerate(files):
    shard = root / str(i % 4)
    shard.mkdir(exist_ok=True)
    os.symlink(path, shard / path.name)
PY

declare -a pids=()
for shard in 0 1 2 3; do
  mkdir -p "$OUTPUT_DIR/shard${shard}"
  (
    source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
    cd "$WORKDIR"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    python -m enhance_joint_cfm.inference \
      --checkpoint "$LOCAL_CKPT" \
      --input "$TMP_ROOT/input/$shard" \
      --output-dir "$OUTPUT_DIR/shard${shard}" \
      --device "npu:${shard}" \
      --semantic-steps 2 --steps 8 --cfg-strength 0.5 --temperature 0.0 \
      --chunk-seconds 10 --overlap-seconds 1 --seed 0 \
      --vocoder-path "$VOCODER_PATH"
  ) >"$OUTPUT_DIR/shard${shard}.log" 2>&1 &
  pids[$shard]=$!
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if [[ "$status" -ne 0 ]]; then
  echo "one or more Transfusion shards failed" >&2
  exit "$status"
fi

for shard in 0 1 2 3; do
  find "$OUTPUT_DIR/shard${shard}" -maxdepth 1 -type f -name 'fileid_*.wav' -exec cp -f {} "$OUTPUT_DIR/" \;
done
test "$(find "$OUTPUT_DIR" -maxdepth 1 -type f -name 'fileid_*.wav' | wc -l)" -eq 1023
find "$OUTPUT_DIR"/shard* -maxdepth 1 -type f -name manifest.jsonl -print0 | xargs -0 cat >"$OUTPUT_DIR/manifest.jsonl"

python - "$OUTPUT_DIR" "$CHECKPOINT" "$INPUT_DIR" <<'PY'
import json, sys
from pathlib import Path
out, checkpoint, input_dir = map(Path, sys.argv[1:])
paths = sorted(out.glob('shard*/summary.json'))
rows = [json.loads(path.read_text()) for path in paths]
meta = {
    'checkpoint': str(checkpoint), 'input_dir': str(input_dir), 'output_dir': str(out),
    'semantic_steps': 2, 'steps': 8, 'cfg_strength': 0.5, 'temperature': 0.0,
    'chunk_seconds': 10.0, 'overlap_seconds': 1.0, 'seed': 0, 'num_shards': 4,
    'processed': sum(int(x.get('processed', 0)) for x in rows),
    'shard_summaries': [str(p) for p in paths],
}
(out / 'inference_meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
PY

echo "TRANSFUSION_URGENT_DONE count=1023 status=0"
