#!/usr/bin/env bash
# Two independent file shards in one VC task; preserve the official file suffix.
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
timuse_root=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
timuse_sense=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE
timuse_data=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1
timuse_out=${1:?absolute output directory required}
timuse_noisy_normalization=${2:-none}
case "$timuse_noisy_normalization" in
  none|peak) ;;
  *) echo 'noisy normalization must be none or peak' >&2; exit 2 ;;
esac
timuse_ckpt=$timuse_sense/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors
timuse_config=$timuse_sense/src/sense/configs/SenSE_CFM_Enhancement_FT.yaml
timuse_vocoder=$timuse_sense/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CFM_CPU_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONPATH="$timuse_root${PYTHONPATH:+:$PYTHONPATH}"
cd "$timuse_root"
mkdir -p "$timuse_out"
test ! -e "$timuse_out/inference_meta.json"
test -f "$timuse_ckpt"
test -f "$timuse_vocoder/bigvgan_generator.pt"
python - "$timuse_out" "$timuse_data" "$timuse_ckpt" "$timuse_config" "$timuse_vocoder" "$timuse_noisy_normalization" <<'PY'
import hashlib,json,sys,socket
from pathlib import Path
from scripts.infer_clean_s3_cfm import paired_files
out,data,checkpoint,config,vocoder=map(Path,sys.argv[1:6])
normalization=sys.argv[6]
pairs=paired_files(data/'nonblind_test_noisy',data/'nonblind_with_label/simulation_non_blind/clean/0',1023)
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
meta=dict(status='running',run_name=out.name,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
 cfm_config=str(config),cfm_config_sha256=digest(config),vocoder_path=str(vocoder),
 cfm_nfe=8,steps=8,semantic_steps=None,semantic_source='paired_clean_s3_v1',
 cfg_strength=.5,cfg_null_mode='token_only',cfm_seed=0,seed=42,
 learning_rate=None,warmup_steps=None,cond_drop_prob=None,batch_per_device=1,
 npu_count=2,num_shards=2,node=socket.gethostname(),chunk_seconds=10.,overlap_seconds=1.,
 clean_preprocessing='mono -> resample24k -> utterance_peak_normalize -> resample16k -> aligned_window_S3',
 noisy_condition='noisy_only',ode_method='euler',sway_sampling_coef=-1.,match_rms=True,
 noisy_normalization=normalization,output_peak_guard=False,output_subtype='PCM_16',
 input_dir=str(data/'nonblind_test_noisy'),clean_dir=str(data/'nonblind_with_label/simulation_non_blind/clean/0'),
 expected_files=1023,processed=0)
(out/'pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')
(out/'inference_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
(out/'wandb_inference_metrics.json').write_text(json.dumps(dict(project='dream-gsr',name=out.name,
 status='running',config=meta,summary={}),indent=2)+'\n')
print('GT_PAIRS_READY',len(pairs),'node',socket.gethostname(),flush=True)
PY
timuse_tmp=$(mktemp -d /tmp/timuse-ft9k-gt.XXXXXX)
trap 'rm -rf "$timuse_tmp"' EXIT
cp "$timuse_ckpt" "$timuse_tmp/model.safetensors"
pids=()
for shard in 0 1; do
  python scripts/infer_urgent_gt_token_cfm_4npu.py \
    --backend s3_sense --cfm-config "$timuse_config" --cfm-ckpt "$timuse_tmp/model.safetensors" \
    --input-dir "$timuse_data/nonblind_test_noisy" \
    --clean-dir "$timuse_data/nonblind_with_label/simulation_non_blind/clean/0" \
    --output-dir "$timuse_out" --workers 2 --worker-index "$shard" \
    --cfg-null-mode token_only --cfg-strength 0.5 --cfm-seed 0 \
    --noisy-normalization "$timuse_noisy_normalization" \
    --vocoder-path "$timuse_vocoder" --seed 42 \
    >"$timuse_out/shard$shard.log" 2>&1 &
  pids+=("$!")
done
timuse_status=0
for pid in "${pids[@]}"; do wait "$pid" || timuse_status=1; done
if [[ $timuse_status -ne 0 ]]; then
  echo 'GT_FAILED: inspect shard logs' >&2
  exit "$timuse_status"
fi
python - "$timuse_out" <<'PY'
import json,sys
from pathlib import Path
import numpy as np
import soundfile as sf
out=Path(sys.argv[1]); meta=json.loads((out/'inference_meta.json').read_text())
pairs=json.loads((out/'pairs.json').read_text()); expected={p['id']:p for p in pairs}
seen=set(); summaries=[]; manifest=[]
for shard in range(2):
 d=out/f'shard{shard}'; s=json.loads((d/'summary.json').read_text()); summaries.append(s)
 assert s['noisy_normalization']==meta['noisy_normalization']
 assert s['output_peak_guard'] is False and s['match_rms'] is True
 for p in d.glob('fileid_*.wav'):
  assert p.stem not in seen and p.stem in expected,p
  wave,sr=sf.read(p); assert sr==24000 and wave.ndim==1 and np.isfinite(wave).all(),p
  assert abs(len(wave)/sr-expected[p.stem]['duration'])<.001,p
  (out/p.name).symlink_to(p.relative_to(out));seen.add(p.stem)
 manifest.extend((d/'manifest.jsonl').read_text().splitlines())
assert seen==set(expected) and sum(s['processed'] for s in summaries)==1023
assert len(manifest)==1023
for line in manifest:
 row=json.loads(line)
 assert row['noisy_normalization']==meta['noisy_normalization']
 assert row['output_peak_guard'] is False and row['output_gain']==1.0
(out/'manifest.jsonl').write_text('\n'.join(manifest)+'\n')
meta.update(status='complete',processed=1023,failed=0,shards=summaries)
(out/'inference_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
(out/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
(out/'wandb_inference_metrics.json').write_text(json.dumps(dict(project='dream-gsr',name=out.name,
 status='complete',config=meta,summary={'inference/processed':1023,'inference/failed':0}),indent=2)+'\n')
print('GT_COMPLETE processed=1023 failed=0',flush=True)
PY
