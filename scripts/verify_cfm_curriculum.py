#!/usr/bin/env python3
"""Audit real CFM traces: exact draws across stages/resume, frame caps and devices."""
import argparse
import importlib.util
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from enhance_cfm.batching import FrameSampler
from enhance_transfusion.batching import load_duration_tables
# Audit on the login host, which intentionally has no torch installation.
packed_spec = importlib.util.spec_from_file_location('cfm_packed_paths',
    Path(__file__).resolve().parents[1]/'online_degrade_pairs'/'packed_paths.py')
packed_module = importlib.util.module_from_spec(packed_spec)
packed_spec.loader.exec_module(packed_module)
PackedRelativePaths = packed_module.PackedRelativePaths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--stress', action='store_true')
    args = parser.parse_args()
    out = args.output
    cfg = yaml.safe_load((out/'config.yaml').read_text())
    recipe = yaml.safe_load(Path(cfg['data']['recipe']).read_text())
    sources = recipe['clean_sources']
    tables = load_duration_tables(cfg['data']['duration_index'], sources)
    paths = [PackedRelativePaths(s['filelist']) for s in sources]
    records = [json.loads(line) for line in (out/'metrics.jsonl').read_text().splitlines()]
    assert records, 'No completed training updates'
    cumulative = 0
    for step, row in enumerate(records, 1):
        assert row['update'] == step, 'Skipped or duplicated update on resume'
        cumulative += row['valid_frames']
        assert row['audio_frames'] == cumulative
        assert math.isfinite(row['loss']) and math.isfinite(row['grad_norm'])
        assert row['padded_frames'] <= cfg['world_size'] * cfg['batch']['frames_per_rank']
    checked, hosts, allocated, reserved = 0, set(), [], []
    for rank in range(cfg['world_size']):
        audit = json.loads((out/f'devices_rank{rank}.json').read_text())
        hosts.add(audit['hostname'])
        assert audit['device'] == audit['s3_device'] == f'npu:{rank}'
        assert audit['dsp_device'].startswith('npu') and audit['gradient_parameters'] > 0
        assert all(t['device'] == audit['device'] for t in audit['tensors'].values())
        sampler = FrameSampler(tables, [s['weight'] for s in sources],
            frame_budget=cfg['batch']['frames_per_rank'], max_samples=cfg['batch']['max_samples'],
            max_seconds=cfg['batch']['max_seconds'], window_samples=cfg['batch']['window_samples'],
            world_size=cfg['world_size'], rank=rank, seed=cfg['seed'], stress=args.stress)
        traced = defaultdict(list)
        for line in (out/f'pairs_rank{rank}.jsonl').read_text().splitlines():
            row = json.loads(line)
            traced[row['update']].append(row)
        iterator = iter(sampler)
        for step in range(1, max(traced, default=0)+1):
            tickets = next(iterator)
            if step not in traced:
                continue
            assert len(traced[step]) == len(tickets)
            for row, (source, index, seed, cursor) in zip(traced[step], tickets):
                assert row['source_index'] == source and row['draw_seed'] == seed
                assert tuple(row['cursor']) == cursor
                assert row['path'] == str(Path(paths[source].info['root']) / paths[source][index])
                assert row['stage'] == records[step-1]['stage']
                assert 'padding_mask' not in row
                checked += 1
        for line in (out/f'memory_rank{rank}.jsonl').read_text().splitlines():
            row = json.loads(line)
            assert row['batch'] * row['max_frames'] <= cfg['batch']['frames_per_rank']
            allocated.append(row['peak_allocated_bytes']/2**30)
            reserved.append(row['peak_reserved_bytes']/2**30)
    assert len(hosts) == 1, 'Ranks span multiple nodes/tasks'
    wandb = json.loads((out/'wandb_run.json').read_text())
    assert wandb['mode'] == 'offline'
    result = dict(updates=len(records), traced_pairs=checked, ranks=cfg['world_size'],
        audio_frames=cumulative, stages=sorted({r['stage'] for r in records}),
        allocated_gib=[min(allocated), max(allocated)], reserved_gib=[min(reserved), max(reserved)],
        wandb_mode=wandb['mode'], passed=True)
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
