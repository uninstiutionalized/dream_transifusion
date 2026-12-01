#!/usr/bin/env bash
set -euo pipefail

# Run frozen OmniASR-CTC latent -> SenSE CFM inference on URGENT2026.
# The launcher owns one VC task with four local NPUs and splits the input
# manifest into disjoint symlink directories so every file is processed once.

if [[ $# -ne 3 ]]; then
  echo "usage: $0 CHECKPOINT INPUT_DIR OUTPUT_DIR" >&2
  exit 2
fi

CHECKPOINT=$(readlink -f "$1")
INPUT_DIR=$(readlink -f "$2")
OUTPUT_DIR=$(readlink -f "$3")
EXPECTED=${EXPECTED:-1023}
NUM_SHARDS=${NUM_SHARDS:-4}
STEPS=${STEPS:-8}
CFG_STRENGTH=${CFG_STRENGTH:-0.5}
CHUNK_SECONDS=${CHUNK_SECONDS:-10}
OVERLAP_SECONDS=${OVERLAP_SECONDS:-1}
VOCODER_PATH=${VOCODER_PATH:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x}

[[ -f "$CHECKPOINT" ]] || { echo "missing checkpoint: $CHECKPOINT" >&2; exit 1; }
[[ -d "$INPUT_DIR" ]] || { echo "missing input directory: $INPUT_DIR" >&2; exit 1; }
[[ -d "$VOCODER_PATH" ]] || { echo "missing vocoder directory: $VOCODER_PATH" >&2; exit 1; }
mkdir -p "$OUTPUT_DIR"

mapfile -t FILES < <(find "$INPUT_DIR" -maxdepth 1 -type f -name 'fileid_*.flac' -printf '%f\n' | sort -V)
[[ "${#FILES[@]}" -eq "$EXPECTED" ]] || {
  echo "unexpected URGENT input count: ${#FILES[@]} expected=$EXPECTED" >&2
  exit 1
}

INPUT_SHARDS="$OUTPUT_DIR/input_shards"
mkdir -p "$INPUT_SHARDS"
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
  mkdir -p "$INPUT_SHARDS/shard${shard}"
done
for index in "${!FILES[@]}"; do
  shard=$((index % NUM_SHARDS))
  ln -sfn "$INPUT_DIR/${FILES[$index]}" "$INPUT_SHARDS/shard${shard}/${FILES[$index]}"
done

# Avoid four simultaneous NFS reads of the multi-GB checkpoint.
LOCAL_CHECKPOINT="/tmp/ctc_latent_cfm_model_60000.pt"
if [[ ! -s "$LOCAL_CHECKPOINT" ]] || [[ "$(stat -c%s "$LOCAL_CHECKPOINT")" != "$(stat -c%s "$CHECKPOINT")" ]]; then
  rm -f "$LOCAL_CHECKPOINT"
  cp "$CHECKPOINT" "$LOCAL_CHECKPOINT"
fi

pids=()
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
  mkdir -p "$OUTPUT_DIR/shard${shard}"
  (
    export WANDB_MODE=offline
    export WANDB_PROJECT=dream-gsr
    export WANDB_RUN_NAME="ctc-latent-cfm60k-urgent-shard${shard}-20261130"
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
    python -u -m enhance_joint_cfm.inference \
      --checkpoint "$LOCAL_CHECKPOINT" \
      --input "$INPUT_SHARDS/shard${shard}" \
      --output-dir "$OUTPUT_DIR/shard${shard}" \
      --device "npu:${shard}" \
      --steps "$STEPS" \
      --cfg-strength "$CFG_STRENGTH" \
      --chunk-seconds "$CHUNK_SECONDS" \
      --overlap-seconds "$OVERLAP_SECONDS" \
      --vocoder-path "$VOCODER_PATH" \
      --seed 0
  ) >"$OUTPUT_DIR/shard${shard}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
[[ "$status" -eq 0 ]] || { echo "one or more inference workers failed" >&2; exit "$status"; }

python - "$OUTPUT_DIR" "$CHECKPOINT" "$INPUT_DIR" "$EXPECTED" "$STEPS" "$CFG_STRENGTH" "$CHUNK_SECONDS" "$OVERLAP_SECONDS" <<'PY'
import json, sys
from pathlib import Path

out, checkpoint, input_dir, expected, steps, cfg, chunk, overlap = sys.argv[1:]
root = Path(out)
rows = []
for shard in sorted(root.glob('shard[0-9]*/manifest.jsonl')):
    rows.extend(json.loads(line) for line in shard.read_text().splitlines() if line.strip())
if len(rows) != int(expected):
    raise SystemExit(f'inference manifest count={len(rows)} expected={expected}')
for row in rows:
    path = Path(row['output'])
    destination = root / path.name
    if destination.exists():
        raise SystemExit(f'duplicate output filename: {destination}')
    destination.symlink_to(path)
(root / 'manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
meta = {
    'status': 'complete', 'checkpoint': checkpoint, 'input_dir': input_dir,
    'output_dir': out, 'processed': len(rows), 'failed': 0,
    'semantic_architecture': 'ctc_latent_cfm',
    'semantic_encoder': 'frozen OmniASR-CTC-300M-v2 final hidden state',
    'semantic_steps': None, 'cfm_steps': int(steps),
    'cfg_strength': float(cfg), 'chunk_seconds': float(chunk),
    'overlap_seconds': float(overlap), 'num_shards': 4,
}
(root / 'inference_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
print('CTC_LATENT_CFM_URGENT_COMPLETE', json.dumps(meta, ensure_ascii=False), flush=True)
PY
