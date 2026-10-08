#!/usr/bin/env bash
# SenSE inference on DNS V1 blind test set — 6 GPUs in parallel (shard by file list).
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
BLIND_DIR="/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/V1_2020_testset/blind_test_set_audio"
OUTPUT_DIR="${PROJECT}/outputs/dns_v1_blind"
SHARD_ROOT="${PROJECT}/meta/dns_v1_blind/shards"
LOGDIR="${PROJECT}/logs/dns_v1_blind_infer_$(date +%Y%m%d_%H%M%S)"
GPUS=(2 3 4 5 6 7)

mkdir -p "$LOGDIR" "$OUTPUT_DIR" "$SHARD_ROOT"

python3 << PY
from pathlib import Path

blind = Path("$BLIND_DIR")
shard_root = Path("$SHARD_ROOT")
wavs = sorted(blind.glob("*.wav"))
gpus = [2, 3, 4, 5, 6, 7]
assert len(wavs) == 600, f"expected 600 wavs, got {len(wavs)}"
n = len(gpus)
for i, gpu in enumerate(gpus):
    shard_dir = shard_root / f"gpu{gpu}"
    if shard_dir.exists():
        for p in shard_dir.iterdir():
            p.unlink()
    else:
        shard_dir.mkdir(parents=True)
    chunk = wavs[i * len(wavs) // n : (i + 1) * len(wavs) // n]
    for w in chunk:
        (shard_dir / w.name).symlink_to(w.resolve())
    print(f"gpu{gpu}: {len(chunk)} files")
PY

for GPU in "${GPUS[@]}"; do
  nohup docker run --rm --gpus all \
    -w "$PROJECT" \
    -v /hpc_stor03:/hpc_stor03 \
    -v /aistor:/aistor \
    -u "$(id -u):$(id -g)" \
    -e CUDA_VISIBLE_DEVICES="$GPU" \
    -e HF_ENDPOINT=https://hf-mirror.com \
    "$IMAGE" \
    bash -lc "
set -euo pipefail
export PYTHONPATH=src
export PYTHONNOUSERSITE=1
accelerate launch --num_processes 1 src/sense/eval/eval_infer_batch.py \
  --seed 0 \
  --llm_model SenSE_LLM_Base \
  --llm_ckpt_file ckpts/SenSE_Base/SenSE_LLM.safetensors \
  --fm_model SenSE_CFM_Base \
  --fm_ckpt_file ckpts/SenSE_Base/SenSE_CFM.safetensors \
  --exp_name dns_v1_blind \
  --save_sample_rate 16000 \
  --testset custom \
  --test_dir \"$SHARD_ROOT/gpu${GPU}\" \
  --output_dir \"$OUTPUT_DIR\" \
  --nfestep 8 \
  --odemethod euler \
  --cfg_strength 0.5 \
  --swaysampling -1 \
  --no_ref_audio
" > "${LOGDIR}/gpu${GPU}.log" 2>&1 &
  echo "[launch] gpu${GPU} pid=$! log=${LOGDIR}/gpu${GPU}.log"
done

cat > "${LOGDIR}/README.txt" <<EOF
DNS V1 blind multi-GPU inference launched at $(date)
Input: ${BLIND_DIR} (600 wav)
Output: ${OUTPUT_DIR}
GPUs: ${GPUS[*]}
Shards: ${SHARD_ROOT}/gpu*
Settings: no_ref_audio, nfe=8, cfg=0.5, sr=16k

Monitor:
  tail -f ${LOGDIR}/gpu2.log
  ls ${OUTPUT_DIR}/*.wav | wc -l
EOF

echo "[launch] logdir=${LOGDIR}"
