#!/usr/bin/env bash
# Chunked SenSE inference (window+hop crossfade) on AATC + URGENT2026 nonblind.
# LLM: online Stage1 150k  |  CFM: clean24k enhancement ft 9000step
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
LLM_CKPT="ckpts/SenSE_LLM_Base_online_16k_stage1/model_150000.safetensors"
FM_CKPT="ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors"

AATC_NOISY="/hpc_stor03/sjtu_home/yiwei.guo/datasets/aatc_testset_v1_release/noisy"
URGENT_NOISY="/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/noisy/0"

CKPT_ROOT="${PROJECT}/ckpts/SenSE_LLM_Base_online_16k_stage1"
INFER_RUN="pipeline_infer_150000step_chunked_cfm9000step"
AATC_OUT="${CKPT_ROOT}/${INFER_RUN}/aatc_testset_v1"
URGENT_OUT="${CKPT_ROOT}/${INFER_RUN}/urgent2026_simulation_non_blind"

AATC_SHARD_ROOT="${PROJECT}/meta/aatc_testset_v1/shards/llm150000_cfm9000step_chunked"
URGENT_SHARD_ROOT="${PROJECT}/meta/urgent2026_nonblind/shards/llm150000_cfm9000step_chunked"
LOGDIR="${PROJECT}/logs/llm150000_aatc_urgent_chunked_$(date +%Y%m%d_%H%M%S)"
GPUS=(0 1 2 3 4 5 6 7)

mkdir -p "$LOGDIR" "$AATC_OUT" "$URGENT_OUT"

make_shards() {
  local noisy_dir="$1"
  local shard_root="$2"
  local pattern="$3"
  python3 - "$noisy_dir" "$shard_root" "$pattern" "${GPUS[@]}" <<'PY'
import sys
from pathlib import Path

noisy = Path(sys.argv[1])
shard_root = Path(sys.argv[2])
pattern = sys.argv[3]
gpus = [int(x) for x in sys.argv[4:]]
files = sorted(noisy.glob(pattern))
assert files, f"no files in {noisy} with {pattern}"
n = len(gpus)
for i, gpu in enumerate(gpus):
    shard_dir = shard_root / f"gpu{gpu}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for p in shard_dir.iterdir():
        p.unlink()
    chunk = files[i * len(files) // n : (i + 1) * len(files) // n]
    for f in chunk:
        (shard_dir / f.name).symlink_to(f.resolve())
    print(f"{shard_root.name} gpu{gpu}: {len(chunk)} files")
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
    -e NUMBA_CACHE_DIR="/tmp/numba_cache_gpu${gpu}" \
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
  --no_ref_audio \
  --window_seconds 10.0 \
  --hop_seconds 9.0
" > "$logfile" 2>&1 &
  echo "[launch] gpu${gpu} pid=$! log=${logfile}"
}

wait_shards() {
  local label="$1"
  local expected="$2"
  local output_dir="$3"
  shift 3
  local logs=("$@")
  while true; do
    local cnt done_n=0
    cnt=$(find "$output_dir" -maxdepth 1 -name '*.wav' 2>/dev/null | wc -l)
    for log in "${logs[@]}"; do
      if rg -q 'Done batch inference' "$log" 2>/dev/null; then
        done_n=$((done_n + 1))
      fi
    done
    echo "[$(date +%H:%M:%S)] ${label}: wav=${cnt}/${expected} shards_done=${done_n}/${#logs[@]}"
    if rg -q 'Traceback|Error executing' "${logs[@]}" 2>/dev/null; then
      echo "[error] ${label} failed"
      rg -n 'Traceback|Error executing' "${logs[@]}" | head -20
      exit 1
    fi
    if [[ "$cnt" -ge "$expected" && "$done_n" -ge "${#logs[@]}" ]]; then
      echo "[done] ${label}"
      break
    fi
    sleep 30
  done
}

make_shards "$AATC_NOISY" "$AATC_SHARD_ROOT" "*.wav"
make_shards "$URGENT_NOISY" "$URGENT_SHARD_ROOT" "*.flac"

aatc_logs=()
urgent_logs=()

echo "[phase] AATC inference on GPUs ${GPUS[*]}"
for GPU in "${GPUS[@]}"; do
  log="${LOGDIR}/aatc_gpu${GPU}.log"
  aatc_logs+=("$log")
  run_infer_shard "$GPU" "$AATC_SHARD_ROOT/gpu${GPU}" "$AATC_OUT" "aatc_testset_v1" 16000 "$log"
  sleep 8
done
wait_shards "AATC" 300 "$AATC_OUT" "${aatc_logs[@]}"

echo "[phase] URGENT inference on GPUs ${GPUS[*]}"
for GPU in "${GPUS[@]}"; do
  log="${LOGDIR}/urgent_gpu${GPU}.log"
  urgent_logs+=("$log")
  run_infer_shard "$GPU" "$URGENT_SHARD_ROOT/gpu${GPU}" "$URGENT_OUT" "urgent2026_nonblind" 24000 "$log"
  sleep 8
done
wait_shards "URGENT" 1023 "$URGENT_OUT" "${urgent_logs[@]}"

cat > "${CKPT_ROOT}/${INFER_RUN}/README.txt" <<EOF
Pipeline inference (LLM + CFM) with chunked window/hop crossfade.

LLM: model_150000.safetensors (SenSE_LLM_Base_online_16k_stage1)
CFM: ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors

Settings: nfe=8, euler, cfg=0.5, no_ref_audio, window=10s, hop=9s
AATC output sr=16k; URGENT output sr=24k
GPUs: ${GPUS[*]}
Launched: $(date)
Logdir: ${LOGDIR}
EOF

echo "[all done] outputs under ${CKPT_ROOT}/${INFER_RUN}/"
