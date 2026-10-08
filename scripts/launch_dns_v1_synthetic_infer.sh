#!/usr/bin/env bash
# DNS V1 synthetic test set inference (no_reverb or with_reverb), 6-GPU shard parallel.
# Usage: launch_dns_v1_synthetic_infer.sh <no_reverb|with_reverb>
set -euo pipefail

SUBSET="${1:?usage: $0 <no_reverb|with_reverb>}"
PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
IMAGE="docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2"
SYN_ROOT="/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/V1_2020_testset/test_set_audio/synthetic"
DATA_DIR="${SYN_ROOT}/${SUBSET}"
OUTPUT_DIR="${PROJECT}/outputs/dns_v1_${SUBSET}"
SHARD_ROOT="${PROJECT}/meta/dns_v1_synthetic/shards/${SUBSET}"
META_DIR="${PROJECT}/meta/dns_v1_synthetic"
LOGDIR="${PROJECT}/logs/dns_v1_${SUBSET}_infer_$(date +%Y%m%d_%H%M%S)"
GPUS=(2 3 4 5 6 7)

mkdir -p "$LOGDIR" "$OUTPUT_DIR" "$SHARD_ROOT" "$META_DIR"

python3 << PY
from pathlib import Path

subset = "$SUBSET"
data_dir = Path("$DATA_DIR")
shard_root = Path("$SHARD_ROOT")
meta_dir = Path("$META_DIR")
noisy_dir = data_dir / "noisy"
clean_dir = data_dir / "clean"
noisy_wavs = sorted(noisy_dir.glob("*.wav"))

def fileid(p: Path) -> str:
    s = p.stem
    return s.split("fileid_")[-1] if "fileid_" in s else s

meta_lines = []
for p in noisy_wavs:
    fid = fileid(p)
    clean = clean_dir / f"clean_fileid_{fid}.wav"
    if not clean.exists():
        raise FileNotFoundError(f"missing clean for {p.name}")
    meta_lines.append(f"{p.stem} {clean} {p}")

meta_path = meta_dir / f"{subset}.meta.scp"
meta_path.write_text("\n".join(meta_lines) + "\n")
print(f"meta: {meta_path} ({len(meta_lines)} lines)")

gpus = [2, 3, 4, 5, 6, 7]
n = len(gpus)
for i, gpu in enumerate(gpus):
    test_shard = shard_root / f"gpu{gpu}"
    prompt_shard = shard_root / f"gpu{gpu}_prompt"
    for d in (test_shard, prompt_shard):
        if d.exists():
            for x in d.iterdir():
                x.unlink()
        else:
            d.mkdir(parents=True)
    chunk = noisy_wavs[i * len(noisy_wavs) // n : (i + 1) * len(noisy_wavs) // n]
    for p in chunk:
        (test_shard / p.name).symlink_to(p.resolve())
        fid = fileid(p)
        clean = clean_dir / f"clean_fileid_{fid}.wav"
        (prompt_shard / p.name).symlink_to(clean.resolve())
    print(f"gpu{gpu}: {len(chunk)} pairs")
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
  --exp_name dns_v1_${SUBSET} \
  --save_sample_rate 16000 \
  --testset custom \
  --test_dir \"$SHARD_ROOT/gpu${GPU}\" \
  --prompt_dir \"$SHARD_ROOT/gpu${GPU}_prompt\" \
  --output_dir \"$OUTPUT_DIR\" \
  --nfestep 8 \
  --odemethod euler \
  --cfg_strength 0.5 \
  --swaysampling -1
" > "${LOGDIR}/gpu${GPU}.log" 2>&1 &
  echo "[launch] ${SUBSET} gpu${GPU} pid=$!"
done

cat > "${LOGDIR}/README.txt" <<EOF
DNS V1 synthetic inference: ${SUBSET}
Data: ${DATA_DIR}
Output: ${OUTPUT_DIR}
GPUs: ${GPUS[*]}
Meta: ${META_DIR}/${SUBSET}.meta.scp
Settings: with clean ref, nfe=8, cfg=0.5, sr=16k
Logs: ${LOGDIR}/gpu*.log
EOF

echo "[launch] ${SUBSET} infer logdir=${LOGDIR}"
