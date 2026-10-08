#!/usr/bin/env python3
"""Read-only training audit; write a compact report alongside the observed logs."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enhance_transfusion.batching import EffectiveFrameSampler, load_duration_tables
# The package __init__ imports audio/torch; this compact index module is pure Python.
module_spec = importlib.util.spec_from_file_location('frame_audit_paths', ROOT/'online_degrade_pairs/packed_paths.py')
path_module = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(path_module)
PackedRelativePaths = path_module.PackedRelativePaths


def read_rows(path):
    # Ignore an unfinished final append while training is still running.
    return [json.loads(line) for line in path.read_text().splitlines() if line.endswith('}')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage-dir', required=True, type=Path)
    p.add_argument('--start-cursor', nargs=2, type=int, default=(0, 0))
    args = p.parse_args()
    out = args.stage_dir
    cfg = json.loads((out/'config.json').read_text())
    runtime = json.loads((out/'runtime.json').read_text())
    b, world = cfg['batch'], runtime['world_size']
    assert runtime['accumulation'] * world == b['reference_world_size']
    assert cfg['model']['semantic_mode'] == cfg['model']['acoustic_mode'] == 'full'
    assert cfg['conditioning'] == dict(pred_condition_prob=0., cond_drop_prob=.2)
    specs = yaml.safe_load(Path(cfg['data']['config']).read_text())['clean_sources']
    durations = load_duration_tables(cfg['data']['duration_index'], specs)
    paths = [PackedRelativePaths(spec['filelist']) for spec in specs]
    logs, audits, traced = [], [], 0
    for rank in range(world):
        sampler = iter(EffectiveFrameSampler(durations, [s['weight'] for s in specs],
            frame_budget=b['frames_per_rank'], max_samples=b['max_samples'], max_seconds=b['max_seconds'],
            world_size=world, rank=rank, reference_world_size=b['reference_world_size'],
            window_samples=b['window_samples'], seed=cfg['seed'], cursor=args.start_cursor))
        trace = read_rows(out/f'pairs_rank{rank}.jsonl')
        updates = sorted({row['update'] for row in trace})
        for update in updates:
            selected = [row for row in trace if row['update'] == update]
            expected = next(sampler)
            assert len(expected) == len(selected), (rank, update)
            for row, (source, index, seed, cursor) in zip(selected, expected):
                path = str(Path(paths[source].info['root'])/paths[source][index])
                assert (row['path'], row['source_index'], row['draw_seed'], tuple(row['cursor'])) == (path, source, seed, cursor)
                assert 0 < row['samples'] <= round(b['max_seconds'] * 24000)
                assert row['stage'] == cfg['training_stage']
                traced += 1
        rows = read_rows(out/f'train_rank{rank}.jsonl')
        assert rows, rank
        for row in rows:
            assert all(math.isfinite(row[k]) for k in ('loss', 'ntp_loss', 'fm_loss', 'grad_norm', 'step_s'))
            assert row['generated_tokens'] == row['fraction_predicted'] == 0
            assert row['max_mel_frames'] * (row['local_samples']//runtime['accumulation']) <= b['frames_per_rank']
            if not b.get('micro_frames', 0):
                assert row['forward_backward_passes'] == row['accumulation_batches'] == runtime['accumulation']
        logs.append(rows)
        audit = json.loads((out/f'devices_rank{rank}.json').read_text())
        for name in ('semantic', 'acoustic', 'condition_encoder'):
            assert audit[name]['device'] == f'npu:{rank}'
        for name in ('semantic', 'acoustic'):
            assert audit[name]['trainable'] == 440467456
        for info in audit['actual_inputs'].values():
            assert info['device'] == f'npu:{rank}'
        assert audit['frontend']['s3_model'] == f'npu:{rank}'
        audits.append(audit)
    common = min(rows[-1]['update'] for rows in logs)
    comparable = [[r for r in rows if r['update'] <= common] for rows in logs]
    for rows in zip(*comparable):
        assert len({(r['update'], r['samples'], r['valid_frames'], tuple(r['cursor'])) for r in rows}) == 1
    steady = [r['step_s'] for r in comparable[0][1:]] or [comparable[0][0]['step_s']]
    report = dict(status='ok', world_size=world, reference_world_size=b['reference_world_size'],
        accumulation=runtime['accumulation'], common_update=common, traced_samples=traced,
        global_frame_cap=b['reference_world_size']*b['frames_per_rank'],
        observed_steady_updates=len(steady), step_s_p50=statistics.median(steady),
        step_s_range=[min(steady), max(steady)],
        peak_allocated_gib=max(r['peak_allocated_gib'] for rows in comparable for r in rows),
        peak_reserved_gib=max(r['peak_reserved_gib'] for rows in comparable for r in rows),
        consumed_audio_hours=comparable[0][-1]['consumed_audio_hours'],
        final_cursor=comparable[0][-1]['cursor'], all_model_inputs_on_npu=True)
    (out/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
