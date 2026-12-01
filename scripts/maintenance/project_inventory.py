#!/usr/bin/env python3
"""Read-only inventory of configs, saved runs, evaluation evidence and temp candidates.

Writes the inventory under experiment_docs. Does not load model weights or delete files.
"""
from __future__ import annotations
import argparse
import copy
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path
from collections import Counter, defaultdict
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiment_docs/inventory_20261130'
ROOTS = [ROOT/'runs', ROOT/'gse_baseline/runs']
SKIP = {'.git', '__pycache__', 'site-packages', 'node_modules', 'source', 'source_snapshot',
        'withdrawn_source', 'wandb', 'tensorboard', 'tensorboard_per_step'}
TEMP = re.compile(r'smoke|debug|bench|profiler|^local_bucket_|^native_pipe_|^native_formal_|startup_fail|init_failed', re.I)
EVIDENCE = re.compile(r'bigvgan|parity|alignment_audit|waveform_audit|gain_audit|gt_gain|device_audit|npu_dsp|gelu|validation|invariants', re.I)
CKPT = re.compile(r'^(?:model_|checkpoint(?:_step)?[_-])(\d+)')
SUMMARY_NAMES = {'summary.json','latest.json','runtime.json','run_metadata.json','inference_meta.json',
                 'wandb_run.json','plan.json','config.json','config.yaml','resolved_config.yaml',
                 'run_config.json','training_config.json','status.json','report.json'}
METRIC_NAMES = {'_dnsmos.json','_utmos.json','_nisqa.json','urgent2026_metrics.json'}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str)+'\n')
    tmp.replace(path)


def load(path):
    try:
        return yaml.safe_load(path.read_text()) if path.suffix in ('.yaml','.yml') else json.loads(path.read_text())
    except Exception as error:
        return {'_read_error': str(error)}


def merge(base, extra):
    result=copy.deepcopy(base)
    for k,v in extra.items():
        if isinstance(v,dict) and isinstance(result.get(k),dict): result[k]=merge(result[k],v)
        else: result[k]=copy.deepcopy(v)
    return result


def inherited(path, seen=()):
    path=path.resolve()
    if path in seen: raise ValueError('inheritance cycle')
    data=load(path)
    if not isinstance(data,dict):return data,[str(path)]
    parent=data.get('extends')
    if not parent:return data,[str(path)]
    if not isinstance(parent,str):raise ValueError('non-string extends')
    base, chain=inherited(path.parent/parent,(*seen,path))
    return merge(base,{k:v for k,v in data.items() if k!='extends'}),chain+[str(path)]


def family(path, config=None):
    text=str(path).lower(); cfg=config or {}; model=cfg.get('model',{})
    if not isinstance(model,dict):model={}
    architecture=model.get('semantic_architecture') or cfg.get('model_type') or cfg.get('architecture')
    if architecture=='ctc_latent_cfm' or 'ctc_latent' in text:return 'CTC latent + CFM'
    if architecture=='native_latent_cfm' or 'native_latent' in text:return 'Native DLM latent + CFM'
    if 'transfusion' in text and not any(s in text for s in ['_data','_durations','_emilia']):
        if 'dream' in text or architecture=='dream7b':return 'Dream K/V Transfusion'
        if 'qwen' in text:return 'Qwen Transfusion (historical)'
    if 'bridge' in text or 'legacy_input' in text:return 'CFM / Bridge variants'
    if 'longcat' in text:
        if 'dlm' in text:return 'Dream + LongCat tokens'
        if 'rate_matched' in text:return 'LongCat rate-matched CFM'
        if 'noisy' in text:return 'LongCat noisy-token CFM'
        return 'LongCat clean-token CFM / codec'
    if 'native_ar' in text or '/ar/' in text:return 'Native AR'
    if 'native' in text:return 'Native Audio DLM / retired experiments'
    if any(s in text for s in ['wavtokenizer','wavlm','train_s3','train_varlen','train_en75']):return 'Dream discrete-token'
    if 'timuse_paper' in text:return 'TIMUSE paper FT9k'
    if any(s in text for s in ['cfm','sense_paper']):return 'S3 CFM'
    for s in ['streamfm','metis','bsrnn','gap_urgenet','rt_semamba','semamba','reuse','anyenhance']:
        if s in text:return 'External: '+s
    return 'Shared / other'


def fields(config):
    if not isinstance(config,dict):return {}
    keys=('model','model_type','architecture','audio_backend','audio_codebook_size','audio_token_rate',
          'semantic_backbone','lora_r','lora_rank','cfm','conditioning','batch','optim','training','train',
          'stages','runtime','inference','data','frontend','tokenizer','step_plan','training_stage',
          'world_size','output_dir','s3_root','sense_src','init_checkpoint','resume')
    return {k:config[k] for k in keys if k in config}


def tail_json(path):
    try:
        with path.open('rb') as f:
            f.seek(0,2); length=f.tell(); f.seek(max(0,length-65536))
            lines=f.read().decode(errors='replace').splitlines()
        for line in reversed(lines):
            try:
                d=json.loads(line)
                if isinstance(d,dict):return d
            except ValueError:pass
    except OSError:pass
    return None


def process_snapshot():
    rows=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            text=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            if str(ROOT) not in text and 'gse_baseline' not in text:continue
            if any(s in text for s in ['project_inventory.py','bash -lc','python - <<']):continue
            rows.append({'pid':int(p.name),'command':text})
        except OSError:pass
    return rows


def classify(path):
    name=path.name
    if TEMP.search(name):return 'temporary_candidate'
    if EVIDENCE.search(name):return 'correctness_evidence'
    if any(s in name for s in ['data_index','durations','_packed_','data_final','data_ovrl','transfusion_emilia','noise_final','shards','manifests']):return 'data_index_or_manifest'
    if any(s in name for s in ['tensorboard','comparison','examples','audit','diag','codec_reconstruction']):return 'analysis_or_evidence'
    if name.startswith(('inference','eval')):return 'inference_or_evaluation'
    if name.startswith(('train','cfm_','sense_','native_','ctc_','transfusion_')):return 'training_or_history'
    return 'other_or_group'


def walk_entries(base, errors):
    """Use directory-entry types; avoid one NFS stat per audio output."""
    pending = [base]
    while pending:
        path = pending.pop()
        try:
            with os.scandir(path) as it:
                entries = sorted(it, key=lambda entry: entry.name)
        except OSError as error:
            errors.append(str(error))
            continue
        dirs, files, links = [], [], []
        for entry in entries:
            if entry.is_symlink():
                links.append(entry)
            elif entry.is_dir(follow_symlinks=False):
                if entry.name not in SKIP and not entry.name.endswith('.prof'):
                    dirs.append(Path(entry.path))
            else:
                files.append(entry.name)
        yield path, files, links
        pending.extend(reversed(dirs))


def metric_record(directory):
    record={'directory':str(directory),'scores':{},'files':{},'sample_counts':{},'csv_unique_ids':{}}
    for name in METRIC_NAMES:
        path=directory/name
        if not path.exists():continue
        data=load(path); record['files'][name]=str(path)
        if not isinstance(data,dict):continue
        for k,v in data.items():
            if k in ('SIG','BAK','OVRL','P808','UTMOS','NISQA_MOS','CAcc','WER','CER'):record['scores'][k]=v
        if 'num_utterances' in data:record['sample_counts']['ASR']=data['num_utterances']
        csv_path=path.with_suffix('.csv')
        if csv_path.exists():
            try:
                with csv_path.open() as f:
                    reader=csv.DictReader(f); ids=[]
                    for row in reader:
                        value=row.get('filename') or row.get('file') or row.get('audio_path') or row.get('path') or next(iter(row.values()),'')
                        if str(value).lower() in ('average','mean','avg',''):continue
                        ids.append(Path(str(value)).stem)
                record['sample_counts'][name]=len(ids)
                record['csv_unique_ids'][name]=len(set(ids))
            except Exception as e:record.setdefault('errors',[]).append(str(e))
    return record


def scan():
    configs=[]
    for path in sorted((ROOT/'configs').rglob('*.yaml')):
        try:
            config,chain=inherited(path)
            record={'path':str(path),'family':family(path,config),'inheritance_chain':chain,'resolved':config,
                    'resolution':'extends merged; implicit entrypoint defaults not included'}
            if 'transfusion' in path.parts and isinstance(config,dict) and 'model' in config and 'data_clean24k' not in path.name:
                # Use the actual config loader, without importing model/training code.
                spec=importlib.util.spec_from_file_location('inventory_transfusion_config',ROOT/'enhance_joint_cfm/config.py')
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                try:record['resolved']=module.load_config(path);record['resolution']='actual load_config with defaults and validation'
                except Exception as e:record['validation_error']=str(e)
            configs.append(record)
        except Exception as e:configs.append({'path':str(path),'error':str(e)})
    print('CONFIGS',len(configs),flush=True)
    directories=[]; file_rows=[]; symlinks=[]; metric_dirs=set(); errors=[]; audio_directories=[]
    for base in ROOTS:
        for p,names,links in walk_entries(base,errors):
            depth=len(p.relative_to(base).parts)
            if depth==1:print('SCAN',p.relative_to(ROOT),flush=True)
            audio_names=[name for name in names+[entry.name for entry in links]
                         if Path(name).suffix.lower() in ('.wav','.flac','.mp3','.ogg')]
            if audio_names:
                audio_directories.append({'path':str(p),'count':len(audio_names),
                    'regular_files':sum(Path(n).suffix.lower() in ('.wav','.flac','.mp3','.ogg') for n in names),
                    'sample_names':audio_names[:3]})
            for entry in links:
                link=Path(entry.path)
                try:
                    raw=os.readlink(link)
                    target=os.path.abspath(os.path.join(link.parent,raw))
                    symlinks.append({'path':str(link),'target':target,'raw_target':raw,
                                     'target_resolution':'lexical; existence and chained links not checked'})
                except OSError as error:errors.append(str(error))
                if CKPT.match(link.name):names.append(link.name)
            if p!=base and (depth==1 or TEMP.search(p.name) or (p.parent==base/'gse_baseline_urgent') or (p.parent==base/'gse_baseline_urgent_streaming_100ms')):
                directories.append({'path':str(p),'relative':str(p.relative_to(ROOT)),'kind':classify(p),'family':family(p),
                                    'sample_entries':sorted(names)[:18]})
            for name in names:
                f=p/name
                if name in METRIC_NAMES:metric_dirs.add(p)
                if name in SUMMARY_NAMES or CKPT.match(name) or name in ('train_rank0.jsonl','train.jsonl','train_log.jsonl','metrics.jsonl'):
                    file_rows.append(f)
    print('DIRECTORIES',len(directories),'METRIC_DIRS',len(metric_dirs),flush=True)
    summaries={}; checkpoints=[]; logs={}
    for path in file_rows:
        if CKPT.match(path.name) and path.suffix in ('.pt','.pth','.safetensors','.bin'):
            try:checkpoints.append({'path':str(path),'update':int(CKPT.match(path.name)[1]),'bytes':path.stat().st_size,'symlink':path.is_symlink()})
            except OSError as e:errors.append(str(e))
        elif path.name in SUMMARY_NAMES:
            try:
                if path.stat().st_size<=4*1024**2:summaries[str(path)]=load(path)
            except OSError as e:errors.append(str(e))
        elif path.suffix=='.jsonl':
            last=tail_json(path)
            if last:logs[str(path)]=last
    print('SAVED_METADATA',len(summaries),'CHECKPOINTS',len(checkpoints),flush=True)
    metrics=[metric_record(p) for p in sorted(metric_dirs)]
    for entry in directories:
        prefix=entry['path']+'/'
        entry['checkpoints']=[c for c in checkpoints if c['path'].startswith(prefix)]
        entry['latest_checkpoint_update']=max((c['update'] for c in entry['checkpoints']),default=None)
        # Direct run/stage metadata, not metadata from nested inference outputs.
        entry['metadata_paths']=[p for p in summaries if p.startswith(prefix) and len(Path(p).relative_to(entry['path']).parts)<=2]
        entry['metric_directories']=[m['directory'] for m in metrics if m['directory'].startswith(prefix)]
    return dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),project_root=str(ROOT),
                scan_roots=[str(p) for p in ROOTS],configs=configs,directories=directories,
                checkpoints=checkpoints,metadata=summaries,latest_log_rows=logs,metrics=metrics,
                symlinks=symlinks,audio_directories=audio_directories,
                local_processes=process_snapshot(),scan_errors=errors)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUT/'inventory.json')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(f'Preserve the audit snapshot; choose a new --output: {args.output}')
    data=scan();write(args.output,data)
    print(json.dumps({k:len(data[k]) for k in ['configs','directories','checkpoints','metadata','metrics','symlinks','scan_errors']}),flush=True)


if __name__=='__main__':main()
