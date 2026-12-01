#!/usr/bin/env python3
"""Prepare and apply an explicit, dependency-checked temporary-output manifest.

Only run with --apply after reviewing cleanup_plan.json. Never deletes config/code files.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

from project_inventory import ROOT, OUT, ROOTS, TEMP, EVIDENCE, write, process_snapshot

PROTECT = [ROOT/'runs/native_latent_cfm_joint_20k40k',
           ROOT/'runs/sense_paper_ert_quality_full_noise_87500_8npu_20261029/python_deps',
           ROOT/'gse_baseline/runs/smoke',  # Initial CPU/NPU parity waveforms.
           ROOT/'runs/ctc_latent_cfm_20k40k_canonical_20261125',
           ROOT/'gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu0123_20261129',
           ROOT/'gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu_dsp_20261129',
           ROOT/'gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu_dsp_verified_20261129',
           ROOT/'gse_baseline/runs/gse_baseline_urgent_streaming_100ms/urgent1023_local0123_20261129']
EXTRAS = ['gse_baseline/runs/reuse_batch_b4_10_20261126',
          'gse_baseline/runs/reuse_batch_b4_10_20261126e']


def within(path, parent):
    return path == parent or parent in path.parents


def footprint(path):
    result={'files':0,'bytes':0,'allocated_bytes':0,'symlinks':0,'last_mtime_ns':0,'errors':[]}
    for current,dirs,names in os.walk(path, followlinks=False):
        for name in list(dirs)+names:
            p=Path(current)/name
            try:
                s=p.lstat()
                if stat.S_ISLNK(s.st_mode):
                    result['symlinks']+=1
                    if name in dirs:dirs.remove(name)
                elif stat.S_ISREG(s.st_mode):
                    result['files']+=1;result['bytes']+=s.st_size;result['allocated_bytes']+=s.st_blocks*512
                    result['last_mtime_ns']=max(result['last_mtime_ns'],s.st_mtime_ns)
            except OSError as e:result['errors'].append(str(e))
    return result


def prepare():
    if (OUT/'cleanup_plan.json').exists():raise FileExistsError('Preserve the existing reviewed cleanup manifest')
    inventory=json.loads((OUT/'inventory.json').read_text())
    candidates=[Path(d['path']) for d in inventory['directories'] if d['kind']=='temporary_candidate']
    candidates += [ROOT/x for x in EXTRAS if (ROOT/x).is_dir()]
    candidates=sorted(set(candidates),key=lambda p:(len(p.parts),str(p)))
    candidates=[p for p in candidates if not any(q!=p and q in p.parents for q in candidates)]
    # Search repo-side references, plus saved run metadata and symlink targets.
    search=subprocess.run(['rg','--files','--hidden','-g','!.git','-g','!runs/**',
        '-g','!gse_baseline/runs/**','-g','!gse_baseline/sources/**','-g','!gse_baseline/weights*/**',
        '-g','!experiment_docs/inventory_20261130/**','-g','*.py','-g','*.sh','-g','*.yaml',
        '-g','*.json','-g','*.md'],cwd=ROOT,capture_output=True,text=True,check=True)
    corpus=[]
    for name in search.stdout.splitlines():
        p=ROOT/name
        try:
            if p.stat().st_size <= 2*1024**2:corpus.append((p,p.read_text(errors='replace')))
        except OSError:pass
    for name,data in inventory['metadata'].items():corpus.append((Path(name),json.dumps(data,ensure_ascii=False)))
    processes=process_snapshot()
    records=[]
    for p in candidates:
        reasons=[]; refs=[]; dependencies=[]
        protected=next((q for q in PROTECT if within(p,q)),None)
        if protected:reasons.append('protected formal run or correctness evidence: '+str(protected))
        if p.is_symlink():reasons.append('candidate root is a symlink')
        if not any(within(p,base) and p!=base for base in ROOTS):reasons.append('outside approved result roots')
        for process in processes:
            if str(p) in process['command']:reasons.append('active process '+str(process['pid']))
        for link in inventory['symlinks']:
            target=Path(link['target']); origin=Path(link['path'])
            if within(target,p) and not any(within(origin,c) for c in candidates):
                dependencies.append({'type':'external_symlink','source':str(origin),'target':str(target)})
        for origin, text in corpus:
            if p.name not in text:continue
            if within(origin,p):continue
            candidate_owner=next((c for c in candidates if within(origin,c)),None)
            kind='temporary_reference' if candidate_owner else ('documentation' if origin.suffix=='.md' else 'code_or_config')
            refs.append({'path':str(origin),'kind':kind})
            # Resolved metadata path-bearing values are checked separately below.
            if not candidate_owner and str(origin) in inventory['metadata']:
                data=inventory['metadata'][str(origin)]
                def visit(value, keys=()):
                    if isinstance(value,dict):
                        for k,v in value.items():visit(v,(*keys,k))
                    elif isinstance(value,list):
                        for i,v in enumerate(value):visit(v,(*keys,str(i)))
                    elif isinstance(value,str) and (str(p) in value or str(p.relative_to(ROOT)) in value):
                        key='.'.join(keys)
                        if any(s in key.lower() for s in ['resume','checkpoint','init','manifest','input','recipe','duration_index','source','data','path']):
                            if 'output' not in key.lower():dependencies.append({'type':'saved_run_input','source':str(origin),'key':key,'value':value})
                visit(data)
        if dependencies:reasons.append('retained artifact dependency')
        size=footprint(p)
        if size['errors']:reasons.append('incomplete filesystem inspection')
        # Conservatively retain a named temp folder if it holds a full evaluation.
        evaluations=[m for m in inventory['metrics'] if within(Path(m['directory']),p)]
        if any(any(n>=1000 for n in m['sample_counts'].values()) for m in evaluations):reasons.append('contains full-scale evaluation')
        checkpoint_updates=[c['update'] for c in inventory['checkpoints'] if within(Path(c['path']),p)]
        if checkpoint_updates and max(checkpoint_updates)>=5000:reasons.append('contains nontrivial training checkpoint')
        record={'path':str(p),'relative':str(p.relative_to(ROOT)), 'action':'retain' if reasons else 'review_delete',
                'reason':'; '.join(reasons) if reasons else 'completed temporary smoke/debug/benchmark/profiler output; no retained runtime input dependency found',
                'references':refs,'dependencies':dependencies,'footprint':size,'checkpoint_updates':checkpoint_updates,
                'metrics':evaluations,'reviewed':False}
        records.append(record)
        print(record['action'],record['relative'],round(size['allocated_bytes']/1024**3,3),'GiB','refs',len(refs),'deps',len(dependencies),flush=True)
    write(OUT/'cleanup_plan.json',{'created_at':dt.datetime.now(dt.timezone.utc).isoformat(),
        'authorization':'User approved temporary smoke/debug/benchmark/profiler cleanup and asked Implement the plan.',
        'protected_roots':[str(p) for p in PROTECT],'local_processes':processes,'records':records})


def apply():
    if (OUT/'cleanup_result.json').exists():raise FileExistsError('Cleanup already attempted; preserve its outcomes and audit before any retry')
    plan_path=OUT/'cleanup_plan.json';plan=json.loads(plan_path.read_text())
    if plan.get('review_complete') is not True:raise RuntimeError('Manifest must be reviewed before applying')
    inventory=json.loads((OUT/'inventory.json').read_text());records=plan['records'];result=[]
    for row in records:
        if row['action']!='delete':continue
        p=Path(row['path'])
        if not row.get('reviewed'):raise RuntimeError('Unreviewed path '+str(p))
        if p.is_symlink() or not any(within(p,r) and p!=r for r in ROOTS):raise RuntimeError('Unsafe root '+str(p))
        if any(within(p,r) or within(r,p) for r in PROTECT):raise RuntimeError('Protected root '+str(p))
        if p.resolve()!=p:raise RuntimeError('Symlink in candidate ancestry '+str(p))
        if not p.exists():result.append(dict(path=str(p),status='already_absent'));continue
        if any(str(p) in x['command'] for x in process_snapshot()):raise RuntimeError('New active reference '+str(p))
        current=footprint(p)
        if current['errors']:raise RuntimeError('Incomplete filesystem inspection '+str(p))
        if any(current[k]!=row['footprint'][k] for k in ['files','bytes','last_mtime_ns']):
            result.append(dict(path=str(p),status='retained_changed_since_audit'));continue
        # Retain small configs/results plus log tails, without keeping large tensors/traces.
        archived={'original_path':str(p),'record':row,
                  'saved_metadata':{k:v for k,v in inventory['metadata'].items() if within(Path(k),p)},
                  'log_tails':{k:v for k,v in inventory['latest_log_rows'].items() if within(Path(k),p)}}
        for current_dir,dirs,names in os.walk(p,followlinks=False):
            dirs[:]=[d for d in dirs if d not in ('source','source_snapshot','wandb','tensorboard') and not (Path(current_dir)/d).is_symlink()]
            for name in names:
                f=Path(current_dir)/name
                if f.is_symlink() or f.suffix not in ('.log','.txt'):continue
                if len(f.relative_to(p).parts)>2:continue
                try:
                    with f.open('rb') as h:h.seek(0,2);size=h.tell();h.seek(max(0,size-8192));text=h.read().decode(errors='replace')
                    archived.setdefault('text_tails',{})[str(f)]={'original_bytes':size,'last_8192_bytes':text}
                except OSError:pass
        archive_path=OUT/'cleanup_summaries'/(hashlib.sha256(str(p).encode()).hexdigest()[:12]+'.json')
        write(archive_path,archived)
        try:
            shutil.rmtree(p)
            outcome=dict(path=str(p),status='deleted',allocated_bytes=current['allocated_bytes'],
                         bytes=current['bytes'],files=current['files'],summary=str(archive_path))
        except OSError as e:outcome=dict(path=str(p),status='failed_or_partial',error=str(e),summary=str(archive_path))
        result.append(outcome);write(OUT/'cleanup_result.json',{'records':result,'updated_at':dt.datetime.now(dt.timezone.utc).isoformat()})
        print(outcome['status'],row['relative'],flush=True)
    write(OUT/'cleanup_result.json',{'records':result,'updated_at':dt.datetime.now(dt.timezone.utc).isoformat()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--apply',action='store_true');a=p.parse_args()
    apply() if a.apply else prepare()
