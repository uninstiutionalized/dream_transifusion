#!/usr/bin/env python3
"""Check real file tickets, mixed sample rates and spawned dynamic-frame workers."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from enhance_transfusion.config import load_config
from enhance_transfusion.data import create_loader

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/transfusion/qwen3_06b_prefix.yaml')
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(cfg['runtime']['cpu_threads'])
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    loader = create_loader(cfg, num_processes=world, rank=rank)
    expected = iter(loader.batch_sampler)
    iterator = iter(loader)
    report = dict(rank=rank, world_size=world, hostname=os.uname().nodename, batches=[])
    for _ in range(3):
        begin = time.perf_counter()
        rows, tickets = next(iterator), next(expected)
        assert len(rows) == len(tickets)
        for row, (source, index, seed, cursor) in zip(rows, tickets):
            a, b = row['clean'], row['degraded']
            assert a.shape == b.shape and a.ndim == 1 and 0 < a.numel() <= 720000
            assert a.isfinite().all() and b.isfinite().all()
            assert row['metadata']['draw_seed'] == seed and tuple(row['cursor']) == cursor
            assert row['metadata']['path'] == str(loader.dataset.sources[source].manifest.resolve(index))
        report['batches'].append(dict(samples=len(rows), cursor=list(tickets[0][-1]),
            seconds=sum(row['clean'].numel()/24000 for row in rows),
            data_s=time.perf_counter()-begin))
    loader.batch_sampler.close()
    for _ in iterator:
        pass
    if hasattr(iterator, '_shutdown_workers'):
        iterator._shutdown_workers()
    report['status'] = 'ok'
    target = args.output.with_name(args.output.stem+f'_rank{rank}'+args.output.suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2)+'\n')
    print('TF_DATA_VERIFIED '+json.dumps(report), flush=True)

if __name__ == '__main__':
    main()
