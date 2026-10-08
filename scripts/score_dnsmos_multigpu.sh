#!/usr/bin/env bash
# Multi-GPU DNSMOS from the host: one Docker container per GPU.
#
# Example:
#   bash scripts/score_dnsmos_multigpu.sh \
#     --gpus 4,5,6,7 \
#     --workers 8 \
#     --data-config configs/data/en75_mls25.yaml \
#     --out-dir /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/bench/_dnsmos_scores/en75_mls25
#
# Extra args after -- are forwarded to scripts/score_dnsmos_multigpu.py
# (e.g. --limit 500 --resume --manifest configs/manifests/ljspeech.json).
set -euo pipefail

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
IMG=${IMG:-docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:v1.3}

GPUS="0"
WORKERS=8
OUT_DIR=""
PY_ARGS=()

usage() {
  sed -n '2,14p' "$0"
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS=${2:?}; shift 2 ;;
    --workers) WORKERS=${2:?}; shift 2 ;;
    --out-dir) OUT_DIR=${2:?}; shift 2 ;;
    -h|--help) usage ;;
    --)
      shift
      PY_ARGS+=("$@")
      break
      ;;
    *)
      PY_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$OUT_DIR" ]]; then
  echo "error: --out-dir is required" >&2
  usage
fi

IFS=',' read -r -a GPU_ARR <<<"$GPUS"
N=${#GPU_ARR[@]}
if [[ "$N" -lt 1 ]]; then
  echo "error: empty --gpus" >&2
  exit 2
fi

mkdir -p "$OUT_DIR/logs" "$OUT_DIR/shards"

run_py() {
  local gpu=$1
  shift
  docker run --rm --gpus "device=${gpu}" \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e PYTHONUNBUFFERED=1 \
    -e OMP_NUM_THREADS=1 \
    -e MKL_NUM_THREADS=1 \
    -e OPENBLAS_NUM_THREADS=1 \
    -e NUMEXPR_NUM_THREADS=1 \
    -e VECLIB_MAXIMUM_THREADS=1 \
    -e DNSMOS_ORT_INTRA_THREADS=1 \
    -e DNSMOS_ORT_INTER_THREADS=1 \
    -w "$WORKDIR" "$IMG" \
    python scripts/score_dnsmos_multigpu.py "$@"
}

echo "[$(date -Is)] prepare shards on GPU ${GPU_ARR[0]} (n=$N workers=$WORKERS out=$OUT_DIR)"
run_py "${GPU_ARR[0]}" \
  --out-dir "$OUT_DIR" \
  --gpus "$GPUS" \
  --workers "$WORKERS" \
  --prepare-only \
  "${PY_ARGS[@]}"

pids=()
for i in "${!GPU_ARR[@]}"; do
  gpu=${GPU_ARR[$i]}
  log="$OUT_DIR/logs/shard$(printf '%02d' "$i").gpu${gpu}.log"
  echo "[$(date -Is)] launch shard $i on GPU $gpu -> $log"
  resume_args=()
  for a in "${PY_ARGS[@]+"${PY_ARGS[@]}"}"; do
    [[ "$a" == "--resume" ]] && resume_args=(--resume)
  done
  (
    run_py "$gpu" \
      --worker \
      --shard-index "$i" \
      --num-shards "$N" \
      --out-dir "$OUT_DIR" \
      --workers "$WORKERS" \
      ${resume_args[@]+"${resume_args[@]}"}
  ) >"$log" 2>&1 &
  pids+=($!)
done

fail=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "[$(date -Is)] shard $i FAILED (gpu=${GPU_ARR[$i]}); see $OUT_DIR/logs/" >&2
    fail=1
  else
    echo "[$(date -Is)] shard $i ok (gpu=${GPU_ARR[$i]})"
  fi
done

if [[ "$fail" -ne 0 ]]; then
  echo "one or more shards failed; merge skipped" >&2
  exit 1
fi

echo "[$(date -Is)] merge"
run_py "${GPU_ARR[0]}" \
  --out-dir "$OUT_DIR" \
  --gpus "$GPUS" \
  --merge-only

echo "[$(date -Is)] done -> $OUT_DIR/by_source/*/dnsmos.csv  (also dnsmos_all.csv / summary.json)"
