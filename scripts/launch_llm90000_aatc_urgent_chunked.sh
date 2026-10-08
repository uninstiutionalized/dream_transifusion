#!/usr/bin/env bash
# Chunked SenSE inference (window+hop crossfade) on AATC + URGENT2026 nonblind.
# LLM: online Stage1 90k  |  CFM: clean24k enhancement ft 9000step
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
LLM_CKPT="ckpts/SenSE_LLM_Base_online_16k_stage1/model_90000.safetensors"
FM_CKPT="ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors"

AATC_NOISY="/hpc_stor03/sjtu_home/yiwei.guo/datasets/aatc_testset_v1_release/noisy"
URGENT_NOISY="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/noisy/0"

AATC_OUT="${PROJECT}/outputs/aatc_testset_v1_llm90000_cfm9000step_chunked"
URGENT_OUT="${PROJECT}/outputs/urgent2026_nonblind_llm90000_cfm9000step_chunked"
AATC_SHARD_ROOT="${PROJECT}/meta/aatc_testset_v1/shards/llm90000_cfm9000step_chunked"
URGENT_SHARD_ROOT="${PROJECT}/meta/urgent2026_nonblind/shards/llm90000_cfm9000step_chunked"
LOGDIR="${PROJECT}/logs/llm90000_aatc_urgent_chunked_$(date +%Y%m%d_%H%M%S)"
GPUS=(0 1 2 3)

mkdir -p "$LOGDIR" "$AATC_OUT" "$URGENT_OUT" "$AATC_SHARD_ROOT" "$URGENT_SHARD_ROOT"

build_shards() {
  local input_dir="$1"
  local shard_root="$2"
  local pattern="$3"
  python3 << PY
from pathlib import Path

input_dir = Path("$input_dir")
shard_root = Path("$shard_root")
pattern = "$pattern"
gpus = [0, 1, 2, 3]
files = sorted(input_dir.glob(pattern))
if not files:
    raise SystemExit(f"no files matching {pattern} under {input_dir}")
n = len(gpus)
for i, gpu in enumerate(gpus):
    shard_dir = shard_root / f"gpu{gpu}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for p in shard_dir.iterdir():
        p.unlink()
    chunk = files[i * len(files) // n : (i + 1) * len(files) // n]
    for src in chunk:
        (shard_dir / src.name).symlink_to(src.resolve())
    print(f"{shard_root.name}/gpu{gpu}: {len(chunk)} files")
print(f"total={len(files)}")
PY
}

run_infer_shard() {
  local gpu="$1"
  local test_dir="$2"
  local output_dir="$3"
  local exp_name="$4"
  local save_sr="$5"
  local logfile="$6"

  nohup docker run --rm --gpus all \
    -w "$PROJECT" \
    -v /hpc_stor03:/hpc_stor03 \
    -v /aistor:/aistor \
    -u "$(id -u):$(id -g)" \
    -e CUDA_VISIBLE_DEVICES="$gpu" \
    -e HF_ENDPOINT=https://hf-mirror.com \
    "$IMAGE" \
    bash -lc "
set -euo pipefail
export PYTHONPATH=src
export PYTHONNOUSERSITE=1
accelerate launch --num_processes 1 src/sense/eval/eval_infer_batch.py \
  --seed 0 \
  --llm_model SenSE_LLM_Base \
  --llm_ckpt_file $LLM_CKPT \
  --fm_model SenSE_CFM_Base \
  --fm_ckpt_file $FM_CKPT \
  --exp_name $exp_name \
  --save_sample_rate $save_sr \
  --testset custom \
  --test_dir \"$test_dir\" \
  --output_dir \"$output_dir\" \
  --nfestep 8 \
  --odemethod euler \
  --cfg_strength 0.5 \
  --swaysampling -1 \
  --window_seconds 10.0 \
  --hop_seconds 9.0 \
  --no_ref_audio
" > "$logfile" 2>&1 &
}

wait_logs() {
  local label="$1"
  shift
  local logs=("$@")
  while true; do
    local done_count=0
    for logfile in "${logs[@]}"; do
      if rg -q 'Done batch inference' "$logfile" 2>/dev/null; then
        done_count=$((done_count + 1))
      elif rg -q 'Traceback|Error executing' "$logfile" 2>/dev/null; then
        echo "[error] ${label} failed; see ${logfile}" >&2
        return 1
      fi
    done
    if [[ "$done_count" -eq "${#logs[@]}" ]]; then
      break
    fi
    sleep 20
  done
}

build_shards "$AATC_NOISY" "$AATC_SHARD_ROOT" "*.wav"
build_shards "$URGENT_NOISY" "$URGENT_SHARD_ROOT" "*.flac"

aatc_logs=()
for GPU in "${GPUS[@]}"; do
  logfile="${LOGDIR}/aatc_gpu${GPU}.log"
  run_infer_shard "$GPU" "${AATC_SHARD_ROOT}/gpu${GPU}" "$AATC_OUT" \
    "aatc_testset_v1_llm90000_cfm9000step_chunked" 16000 "$logfile"
  aatc_logs+=("$logfile")
  echo "[launch] AATC gpu${GPU} log=${logfile}"
done

echo "[wait] AATC shards..."
wait_logs AATC "${aatc_logs[@]}"
echo "[done] AATC wav count=$(find "$AATC_OUT" -name '*.wav' | wc -l)"

urgent_logs=()
for GPU in "${GPUS[@]}"; do
  logfile="${LOGDIR}/urgent_gpu${GPU}.log"
  run_infer_shard "$GPU" "${URGENT_SHARD_ROOT}/gpu${GPU}" "$URGENT_OUT" \
    "urgent2026_nonblind_llm90000_cfm9000step_chunked" 24000 "$logfile"
  urgent_logs+=("$logfile")
  echo "[launch] URGENT gpu${GPU} log=${logfile}"
done

echo "[wait] URGENT shards..."
wait_logs URGENT "${urgent_logs[@]}"
echo "[done] URGENT wav count=$(find "$URGENT_OUT" -name '*.wav' | wc -l)"

cat > "${LOGDIR}/README.txt" <<EOF
Chunked SenSE inference finished at $(date)
LLM: ${LLM_CKPT}
CFM: ${FM_CKPT}
Window/hop: 10.0s / 9.0s
Settings: nfe=8, euler, cfg=0.5, no_ref_audio

AATC (300 wav, sr=16k): ${AATC_OUT}
URGENT (1023 flac->wav, sr=24k): ${URGENT_OUT}
GPUs: ${GPUS[*]} (sequential phases, one shard per GPU)
EOF

echo "[pipeline] complete logdir=${LOGDIR}"
