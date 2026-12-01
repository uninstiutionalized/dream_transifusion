#!/usr/bin/env bash
# Fresh clean S3 extraction, using the validated 10-file pipeline and 60k EMA.
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
gt_root=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
gt_data=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1
gt_out=${1:?absolute output directory required}
gt_workers=${2:-2}
[[ "$gt_workers" =~ ^[1-8]$ ]] || { echo 'workers must be 1..8' >&2; exit 2; }
gt_ckpt=$gt_root/runs/cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111/model_60000.pt
gt_config=$gt_root/runs/gt_s3_cfm_inference_20261115.yaml
gt_vocoder=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CFM_CPU_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONPATH="$gt_root${PYTHONPATH:+:$PYTHONPATH}"
cd "$gt_root"
mkdir -p "$gt_out"
test ! -e "$gt_out/inference_meta.json"
test -f "$gt_ckpt"
test -f "$gt_config"
test -f "$gt_vocoder/bigvgan_generator.pt"
python - "$gt_out" "$gt_data" "$gt_ckpt" "$gt_config" "$gt_vocoder" "$gt_workers" <<'PY'
import hashlib,json,sys,socket
from pathlib import Path
from scripts.infer_clean_s3_cfm import paired_files
out,data,checkpoint,config,vocoder=map(Path,sys.argv[1:6])
workers=int(sys.argv[6])
assert out.is_absolute()
pairs=paired_files(data/'nonblind_test_noisy',data/'nonblind_with_label/simulation_non_blind/clean/0',1023)
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
meta=dict(status='running',run_name=out.name,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
 checkpoint_update=60000,checkpoint_weights='EMA',
 cfm_config=str(config),cfm_config_sha256=digest(config),vocoder_path=str(vocoder),
 cfm_nfe=8,steps=8,semantic_steps=None,semantic_source='fresh_paired_clean_s3_v1',
 cfg_strength=.5,cfg_null_mode='token_and_noisy',cfm_seed=0,seed=0,
 learning_rate=None,warmup_steps=None,cond_drop_prob=None,batch_per_device=1,
 npu_count=workers,num_shards=workers,node=socket.gethostname(),chunk_seconds=10.,overlap_seconds=1.,
 clean_preprocessing='mono -> resample24k -> utterance_peak_normalize -> resample16k -> aligned_window_S3',
 noisy_condition='noisy_only',ode_method='euler',sway_sampling_coef=-1.,match_rms=True,
 noisy_normalization='none',output_peak_guard=False,output_subtype='PCM_16',
 input_dir=str(data/'nonblind_test_noisy'),clean_dir=str(data/'nonblind_with_label/simulation_non_blind/clean/0'),
 expected_files=1023,processed=0)
plan=json.loads((out/'evaluation_plan.json').read_text())
assert workers==plan['inference_npu']
for key in ('checkpoint','cfm_config','cfg_strength','cfg_null_mode','cfm_seed',
            'noisy_normalization','output_peak_guard','match_rms'):
 assert meta[key]==plan[key],key
(out/'pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')
(out/'inference_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
(out/'wandb_inference_metrics.json').write_text(json.dumps(dict(project='dream-gsr',name=out.name,
 status='running',config=meta,summary={}),indent=2)+'\n')
print('GT_PAIRS_READY',len(pairs),'node',socket.gethostname(),flush=True)
PY
gt_tmp=$(mktemp -d /tmp/s3-cfm60k-clean-gt.XXXXXX)
trap 'rm -rf "$gt_tmp"' EXIT
cp "$gt_ckpt" "$gt_tmp/model_60000.pt"
pids=()
for ((shard=0; shard<gt_workers; shard++)); do
  python scripts/infer_urgent_gt_token_cfm_4npu.py \
    --backend s3_sense --cfm-config "$gt_config" --cfm-ckpt "$gt_tmp/model_60000.pt" \
    --input-dir "$gt_data/nonblind_test_noisy" \
    --clean-dir "$gt_data/nonblind_with_label/simulation_non_blind/clean/0" \
    --output-dir "$gt_out" --workers "$gt_workers" --worker-index "$shard" \
    --cfg-null-mode token_and_noisy --cfg-strength 0.5 --cfm-seed 0 \
    --noisy-normalization none --token-perturb clean --mel-perturb none \
    --vocoder-path "$gt_vocoder" --seed 0 \
    >"$gt_out/shard$shard.log" 2>&1 &
  pids+=("$!")
done
gt_status=0
for pid in "${pids[@]}"; do wait "$pid" || gt_status=1; done
if [[ $gt_status -ne 0 ]]; then
  echo 'GT_FAILED: inspect shard logs' >&2
  exit "$gt_status"
fi
python - "$gt_out" <<'PY'
import json,sys
from pathlib import Path
import numpy as np
import soundfile as sf
out=Path(sys.argv[1]); meta=json.loads((out/'inference_meta.json').read_text())
pairs=json.loads((out/'pairs.json').read_text()); expected={p['id']:p for p in pairs}
seen=set(); summaries=[]; manifest=[]
for shard in range(meta['num_shards']):
 d=out/f'shard{shard}'; s=json.loads((d/'summary.json').read_text()); summaries.append(s)
 for key in ('cfg_strength','cfg_null_mode','cfm_seed','cfm_nfe','noisy_normalization',
             'output_peak_guard','match_rms','output_subtype','cfm_config','vocoder_path'):
  assert s[key]==meta[key],(shard,key)
 assert s['token_perturb']=='clean' and s['mel_perturb']=='none'
 assert s['file_ids'] is None and s['device']==f'npu:{shard}'
 for p in d.glob('fileid_*.wav'):
  assert p.stem not in seen and p.stem in expected,p
  wave,sr=sf.read(p); assert sr==24000 and wave.ndim==1 and np.isfinite(wave).all(),p
  assert abs(len(wave)/sr-expected[p.stem]['duration'])<.001,p
  assert p.with_suffix('.tokens.json').is_file(),p
  (out/p.name).symlink_to(p.relative_to(out));seen.add(p.stem)
 manifest.extend((d/'manifest.jsonl').read_text().splitlines())
assert seen==set(expected) and sum(s['processed'] for s in summaries)==1023
assert len(manifest)==1023
for line in manifest:
 row=json.loads(line)
 assert row['noisy_normalization']=='none'
 assert row['output_peak_guard'] is False and row['output_gain']==1.0
(out/'manifest.jsonl').write_text('\n'.join(manifest)+'\n')
meta.update(status='complete',processed=1023,failed=0,shards=summaries)
(out/'inference_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
(out/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
(out/'wandb_inference_metrics.json').write_text(json.dumps(dict(project='dream-gsr',name=out.name,
 status='complete',config=meta,summary={'inference/processed':1023,'inference/failed':0}),indent=2)+'\n')
print('GT_COMPLETE processed=1023 failed=0',flush=True)
PY
