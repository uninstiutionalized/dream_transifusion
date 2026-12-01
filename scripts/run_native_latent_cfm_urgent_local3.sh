#!/usr/bin/env bash
set -euo pipefail

# Local three-NPU URGENT run for the Native latent CFM checkpoint.  This is
# deliberately separate from the four-NPU VC launcher because the workstation
# cards are already shared by unrelated services.
ROOT=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
CHECKPOINT=${1:?checkpoint}
INPUT_DIR=${2:?input directory}
OUTPUT_DIR=${3:?output directory}
VOCODER_PATH=${VOCODER_PATH:-/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x}
DEVICES=(4 5 6)
EXPECTED=1023

test -f "$CHECKPOINT"
test -d "$INPUT_DIR"
test -d "$VOCODER_PATH"
mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/input_shards"
mapfile -t FILES < <(find "$INPUT_DIR" -maxdepth 1 -type f -name 'fileid_*.flac' -printf '%f\n' | sort -V)
test "${#FILES[@]}" -eq "$EXPECTED"
for shard in 0 1 2; do mkdir -p "$OUTPUT_DIR/input_shards/shard${shard}" "$OUTPUT_DIR/shard${shard}"; done
for i in "${!FILES[@]}"; do
  shard=$((i % 3))
  ln -sfn "$INPUT_DIR/${FILES[$i]}" "$OUTPUT_DIR/input_shards/shard${shard}/${FILES[$i]}"
done

LOCAL_CHECKPOINT=$OUTPUT_DIR/.model_60000_local.pt
if [[ ! -s "$LOCAL_CHECKPOINT" ]] || [[ "$(stat -c%s "$LOCAL_CHECKPOINT")" != "$(stat -c%s "$CHECKPOINT")" ]]; then
  cp "$CHECKPOINT" "$LOCAL_CHECKPOINT"
fi

pids=()
for index in 0 1 2; do
  device=${DEVICES[$index]}
  docker run --rm --runtime=ascend --shm-size=16g \
    --name "cgy-native-latent-cfm-urgent-20261201-${device}" \
    -e ASCEND_VISIBLE_DEVICES="$device" -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
    -e OPENBLAS_NUM_THREADS=4 -e NUMEXPR_NUM_THREADS=4 -e PYTHONUNBUFFERED=1 \
    -e WANDB_MODE=offline -e WANDB_PROJECT=dream-gsr \
    -v /aistor/sjtu/hpc_stor01/home/chenguanyu:/aistor/sjtu/hpc_stor01/home/chenguanyu \
    -w "$ROOT" hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6 \
    bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh && python -u -m enhance_joint_cfm.inference \
      --checkpoint $LOCAL_CHECKPOINT --input $OUTPUT_DIR/input_shards/shard${index} \
      --output-dir $OUTPUT_DIR/shard${index} --device npu:0 --semantic-steps 2 --steps 8 \
      --cfg-strength 0.5 --temperature 0.0 --chunk-seconds 10 --overlap-seconds 1 --seed 0 \
      --vocoder-path $VOCODER_PATH" >"$OUTPUT_DIR/shard${index}.log" 2>&1 &
  pids[$index]=$!
done

status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
test "$status" -eq 0
for shard in 0 1 2; do find "$OUTPUT_DIR/shard${shard}" -maxdepth 1 -type f -name 'fileid_*.wav' -exec ln -sfn {} "$OUTPUT_DIR/" \;; done
test "$(find "$OUTPUT_DIR" -maxdepth 1 -type l -name 'fileid_*.wav' | wc -l)" -eq "$EXPECTED"
find "$OUTPUT_DIR"/shard* -maxdepth 1 -type f -name manifest.jsonl -print0 | xargs -0 cat >"$OUTPUT_DIR/manifest.jsonl"
python - "$OUTPUT_DIR" "$CHECKPOINT" "$INPUT_DIR" <<'PY'
import json, sys
from pathlib import Path
out, ckpt, inp = map(Path, sys.argv[1:])
meta = {'status':'complete','checkpoint':str(ckpt),'input_dir':str(inp),
        'output_dir':str(out),'processed':len(list(out.glob('fileid_*.wav'))),
        'failed':0,'semantic_architecture':'native_latent_cfm',
        'semantic_steps':2,'cfm_steps':8,'cfg_strength':0.5,
        'chunk_seconds':10.0,'overlap_seconds':1.0,'devices':[4,5,6]}
(out/'inference_meta.json').write_text(json.dumps(meta, indent=2)+'\n')
print('NATIVE_LATENT_CFM_URGENT_COMPLETE', json.dumps(meta), flush=True)
PY
