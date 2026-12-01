#!/usr/bin/env python3
"""Package URGENT examples and render the paper-model listening page.

Select the largest mean (Dream MOS - Clean-GT MOS) across paper and self-trained
models. No inference, rescoring, resampling or amplitude changes are performed.
"""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import soundfile as sf

from clean_gt_listen_page import render_listen_page

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/clean_gt_nisqa_examples_20261130'
DATA = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1')
RUNS = {
    'paper_gt': ROOT / 'gse_baseline/runs/gse_baseline_urgent/timuse_paper_ft9k_clean_s3_raw_gain_20261129',
    'paper_dream': ROOT / 'runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2_cfg_token_only',
    'self_gt': ROOT / 'runs/inference_urgent26_s3_cfm60k_clean_gt_fixed_20261129',
    'self_dream': ROOT / 'runs/inference_urgent26_aligned10s_dream_s3_60k_20261115',
}
def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores, manifests, transcripts, metric_paths = {}, {}, {}, {}
    expected = {f'fileid_{i}' for i in range(1,1024)}
    for key, root in RUNS.items():
        evaluation = root / ('eval' if key == 'paper_dream' else 'eval_ascend')
        path = evaluation / '_nisqa.csv'
        with path.open() as handle:
            rows = [r for r in csv.DictReader(handle) if r['filename'] != 'Average']
        assert len(rows) == 1023 and {Path(r['filename']).stem for r in rows} == expected
        scores[key] = {Path(r['filename']).stem: {k:float(v) for k,v in r.items() if k != 'filename'} for r in rows}
        metric_paths[key] = str(path)
        manifests[key] = {Path(r['input_path']).stem:r for r in map(json.loads,(root/'manifest.jsonl').read_text().splitlines())}
        transcripts[key] = {}
        for path in (evaluation/'urgent2026').glob('transcripts*.jsonl'):
            for row in map(json.loads,path.read_text().splitlines()):
                transcripts[key][row['utt_id']] = {k:row[k] for k in ('reference','hypothesis')}
    rankings = []
    for uid in expected:
        delta = {model:scores[model+'_dream'][uid]['NISQA_MOS']-scores[model+'_gt'][uid]['NISQA_MOS'] for model in ('paper','self')}
        rankings.append(dict(id=uid, **delta, mean_delta=sum(delta.values())/2))
    rankings.sort(key=lambda r:(-r['mean_delta'],r['id']))
    write(OUT/'rankings.json',rankings)
    examples = []
    selected = rankings[:3]
    for selection in selected:
        uid=selection['id']; directory=OUT/uid; directory.mkdir(exist_ok=True)
        ref=transcripts['self_gt'][uid]['reference']
        item=dict(id=uid, ranking=selection, reference=ref, scores={}, files={}, transcripts={}, manifests={})
        source_paths = {'clean': DATA/'nonblind_with_label/simulation_non_blind/clean/0'/(uid+'.flac'),
                        'noisy': DATA/'nonblind_test_noisy'/(uid+'.flac')}
        for key,root in RUNS.items():
            source_paths[key] = root / ('wav' if key == 'paper_dream' else '') / (uid+'.wav')
        for key,source in source_paths.items():
            destination=directory/(key+source.suffix)
            shutil.copyfile(source,destination)
            digest=hashlib.sha256(destination.read_bytes()).hexdigest()
            assert digest==hashlib.sha256(source.read_bytes()).hexdigest()
            wave,sr=sf.read(destination,dtype='float32',always_2d=True)
            assert np.isfinite(wave).all()
            item['files'][key]=dict(path=str(destination),relative_path=str(destination.relative_to(OUT)),
                source=str(source),source_resolved=str(source.resolve()),sha256=digest,
                sample_rate=sr,samples=len(wave),duration=len(wave)/sr,
                peak=float(np.abs(wave).max()),rms=float(np.sqrt(np.mean(wave.astype('float64')**2))),
                pcm16_saturated_fraction=float(np.mean((wave<=-1)|(wave>=32767/32768))))
            if key in RUNS:
                item['scores'][key]=scores[key][uid]
                item['transcripts'][key]=transcripts[key][uid]
                item['manifests'][key]=manifests[key][uid]
                assert transcripts[key][uid]['reference']==ref
        # Audit the exact saved tokens used for the most recent two GT runs.
        token_files={k:Path(manifests[k][uid]['token_ids_path']) for k in ('paper_gt','self_gt','self_dream')}
        tokens={k:read(v)['chunks'] for k,v in token_files.items()}
        for key,path in token_files.items():
            shutil.copyfile(path,directory/(key+'.tokens.json'))
        assert tokens['paper_gt']==tokens['self_gt']
        spans=['start_sample','valid_samples','sample_rate','window_samples']
        assert len(tokens['self_gt'])==len(tokens['self_dream'])
        for gt,pred in zip(tokens['self_gt'],tokens['self_dream']):
            assert all(gt[k]==pred[k] for k in spans)
            assert len(gt['token_ids'])==len(pred['token_ids'])
        flat=[v for chunk in tokens['self_gt'] for v in chunk['token_ids']]
        assert all(isinstance(v,int) and 0<=v<4096 for v in flat)
        matched=sum(x==y for gt,pred in zip(tokens['self_gt'],tokens['self_dream'])
                    for x,y in zip(gt['token_ids'],pred['token_ids']))
        metadata_keys=['num_tokens','num_chunks','input_samples','output_samples','output_sample_rate','restore_mode']
        assert all(all(manifests[k][uid][f]==manifests['self_gt'][uid][f] for f in metadata_keys) for k in RUNS)
        item['audit']=dict(paper_gt_tokens_equal_self_gt=True,token_range=[min(flat),max(flat)],
            chunk_token_counts=[len(c['token_ids']) for c in tokens['self_gt']],
            gt_dream_window_spans_equal=True,all_four_manifest_lengths_equal=True,
            self_dream_token_accuracy_vs_current_gt=matched/len(flat))
        write(directory/'details.json',item)
        examples.append(item)
    value=dict(dataset='URGENT2026 track1 nonblind 1023',
        selection='Top 3 mean (Dream NISQA_MOS - corrected Clean-GT NISQA_MOS) across the two CFM models',
        metric_paths=metric_paths, runs={k:str(v) for k,v in RUNS.items()},examples=examples,
        limitations=['Selected extremes; not a representative sample.',
            'Paper Dream is historical CUDA inference; other outputs are NPU.',
            'Audio files are exact copies, without resampling or amplitude normalization.',
            'NISQA is a regression estimate and can exceed 5; retain original scores.'])
    write(OUT/'examples.json',value)
    write(OUT/'wandb_analysis_metrics.json',dict(project='dream-gsr',name=OUT.name,status='complete',
        config=dict(selection=value['selection'],inference=False,learning_rate=None,warmup_steps=None,
                    cond_drop_prob=None,cfg_strength=None),
        summary={r['id']+'/'+m+'_nisqa_delta':r[m] for r in selected for m in ('paper','self')}))
    (OUT/'listen.html').write_text(render_listen_page(examples))
    with zipfile.ZipFile(OUT/'listening_examples.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUT.rglob('*')):
            if path.is_file() and path.suffix!='.zip':archive.write(path,path.relative_to(OUT))
    print(json.dumps(dict(output=str(OUT),selected=selected,
         duration={r['id']:r['files']['clean']['duration'] for r in examples}),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
