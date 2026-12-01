"""Merge completed file shards; publish partial status without claiming completion."""
import argparse
import json
from pathlib import Path
import time


def collect(root):
    configs=sorted(root.glob('shard*/config.json'))
    if not configs:return dict(status='waiting',files=0)
    base=json.loads(configs[0].read_text())
    count=base['num_shards'];rows=[];complete=True;seen=set()
    for i in range(count):
        directory=root/f'shard{i}'
        summary=directory/'summary.json'
        progress=directory/'progress.json'
        if summary.exists():
            data=json.loads(summary.read_text());cfg=data['config'];local=data['files']
            for key in ('model','checkpoints','config_sha256','manifest_sha256','device','chunk_ms','precision','cpu_threads'):
                if cfg[key]!=base[key]:raise ValueError(f'Shard config mismatch: {key}')
        else:
            complete=False
            local=json.loads(progress.read_text()) if progress.exists() else []
        for row in local:
            if row['file'] in seen:raise ValueError('Duplicate file across shards')
            seen.add(row['file']);rows.append(row)
    state=dict(status='complete' if complete else 'running',files=len(rows),num_shards=count)
    (root/'collection_status.json').write_text(json.dumps(state,indent=2)+'\n')
    if not complete:return state
    expected={Path(x['path']).stem for x in json.loads(Path(base['manifest']).read_text())['files']}
    if seen!=expected:raise ValueError('Completed shards do not cover the manifest exactly')
    rows.sort(key=lambda r:r['file'])
    if not (root/'summary.json').exists():
        for i in range(count):
            for f in (root/f'shard{i}').iterdir():
                if f.suffix=='.wav' or f.name.endswith('.timing.json'):
                    target=root/f.name
                    if target.exists():raise FileExistsError(target)
                    target.symlink_to(f.relative_to(root))
        config=dict(base,shard_index=None,collected_shards=count)
        summary=dict(config=config,num_files=len(rows),files=rows,status='complete')
        (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        rtf=sum(r['rtf']*r['duration_s'] for r in rows)/sum(r['duration_s'] for r in rows)
        (root/'wandb_metrics.json').write_text(json.dumps(dict(project='dream-gsr',name=root.name,
            config=config,history=rows,summary={'streaming/rtf':rtf}),indent=2)+'\n')
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots',type=Path,nargs='+');p.add_argument('--watch',action='store_true')
    p.add_argument('--timeout',type=float,default=7200)
    a=p.parse_args();start=time.monotonic();previous=None
    while True:
        try:
            states={str(r):collect(r) for r in a.roots}
        except json.JSONDecodeError:
            if not a.watch or time.monotonic()-start>a.timeout:raise
            time.sleep(1)
            continue
        if states!=previous:print(json.dumps(states),flush=True);previous=states
        if all(s['status']=='complete' for s in states.values()):return
        if not a.watch:return
        if time.monotonic()-start>a.timeout:raise TimeoutError('Some CPU validation shards are still unfinished')
        time.sleep(20)


if __name__=='__main__':main()
