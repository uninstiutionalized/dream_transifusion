#!/usr/bin/env bash
# Convert project SCPs to SURE-Eval JSONL and score WavLM-large speaker similarity.
set -euo pipefail

IMAGE="${SURE_EVAL_IMAGE:-docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sure-eval:v1.0}"
PREPARE_IMAGE="${DREAM_GSR_IMAGE:-docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:v1.3}"
SURE_ROOT="${SURE_ROOT:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/sure-evaluation}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU=0
REF_SCP=""
REF_ROOT=""
ENHANCED_SCP=""
ENHANCED_DIR=""
ENHANCED_ROOT=""
OUTPUT_DIR=""

usage() {
  cat <<'EOF'
Usage:
  evaluation/speaker_sim_wavlm.sh \
    --ref-scp PATH --enhanced-scp PATH --output-dir DIR [--gpu N] [--ref-root DIR]

  evaluation/speaker_sim_wavlm.sh \
    --ref-scp PATH --enhanced-dir DIR --output-dir DIR [--gpu N] [--ref-root DIR]

Joins enhanced audio onto clean-reference audio by utterance ID, writes
SURE-Eval JSONL, then scores sim/wavlm-large in the sure-eval image.
Relative paths in --ref-scp are resolved against --ref-root (URGENT clean
spk1.scp needs the dataset root).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ref-scp) REF_SCP="$2"; shift 2 ;;
    --ref-root) REF_ROOT="$2"; shift 2 ;;
    --enhanced-scp) ENHANCED_SCP="$2"; shift 2 ;;
    --enhanced-dir) ENHANCED_DIR="$2"; shift 2 ;;
    --enhanced-root) ENHANCED_ROOT="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$REF_SCP" || -z "$OUTPUT_DIR" ]]; then
  usage >&2
  exit 2
fi
if [[ -z "$ENHANCED_SCP" && -z "$ENHANCED_DIR" ]]; then
  echo "exactly one of --enhanced-scp or --enhanced-dir is required" >&2
  exit 2
fi
if [[ -n "$ENHANCED_SCP" && -n "$ENHANCED_DIR" ]]; then
  echo "exactly one of --enhanced-scp or --enhanced-dir is required" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
PAIRS_JSONL="$OUTPUT_DIR/wavlm_large_sim_pairs.jsonl"
RAW_JSON="$OUTPUT_DIR/wavlm_large_sim_raw.json"

prepare_args=(
  python -m evaluation.wavlm_large_sim prepare
  --ref-scp "$REF_SCP"
  --output-jsonl "$PAIRS_JSONL"
)
if [[ -n "$ENHANCED_SCP" ]]; then
  prepare_args+=(--enhanced-scp "$ENHANCED_SCP")
else
  prepare_args+=(--enhanced-dir "$ENHANCED_DIR")
fi
if [[ -n "$REF_ROOT" ]]; then
  prepare_args+=(--ref-root "$REF_ROOT")
fi
if [[ -n "$ENHANCED_ROOT" ]]; then
  prepare_args+=(--enhanced-root "$ENHANCED_ROOT")
fi

echo "[prepare] writing $PAIRS_JSONL"
docker run --rm -w "$REPO_ROOT" "$PREPARE_IMAGE" "${prepare_args[@]}"

CHECKPOINT="$SURE_ROOT/src/sure_eval/evaluation/nodes/scoring/wavlm_large_sim/checkpoints/wavlm_large_finetune.pth"
BASE_CONFIG="$SURE_ROOT/src/sure_eval/evaluation/nodes/scoring/wavlm_large_sim/checkpoints/huggingface/hub/models--microsoft--wavlm-large/snapshots/c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c/config.json"

echo "[score] gpu=$GPU jsonl=$PAIRS_JSONL"
docker run --rm --network=host \
  --gpus "device=${GPU}" \
  -e CUDA_VISIBLE_DEVICES=0 \
  -w "$SURE_ROOT" \
  -e WAVLM_LARGE_SIM_CHECKPOINT="$CHECKPOINT" \
  -e WAVLM_LARGE_BASE_CONFIG="$BASE_CONFIG" \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  "$IMAGE" \
  python -m sure_eval.evaluation.nodes.scoring.wavlm_large_sim.node \
    --input-jsonl "$PAIRS_JSONL" \
    --device cuda \
    --json \
  >"$RAW_JSON"

echo "[summarize] $OUTPUT_DIR"
docker run --rm -w "$REPO_ROOT" "$PREPARE_IMAGE" \
  python -m evaluation.wavlm_large_sim summarize \
    --raw-json "$RAW_JSON" \
    --pairs-jsonl "$PAIRS_JSONL" \
    --output-dir "$OUTPUT_DIR"
