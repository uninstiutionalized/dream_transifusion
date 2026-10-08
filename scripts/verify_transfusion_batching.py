#!/usr/bin/env python3
"""Audit the real duration inventory with the production CFM frame sampler."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from enhance_cfm.batching import FrameSampler
from enhance_transfusion.batching import load_duration_tables
from enhance_transfusion.config import load_config

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/transfusion/qwen3_06b_prefix.yaml')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--windows', type=int, default=16)
    args = p.parse_args()
    cfg = load_config(args.config)
    recipe = yaml.safe_load(Path(cfg['data']['config']).read_text())
    specs, b = recipe['clean_sources'], cfg['batch']
    durations = load_duration_tables(cfg['data']['duration_index'], specs)
    sampler = FrameSampler(durations, [s['weight'] for s in specs],
        frame_budget=b['frames_per_rank'], max_samples=b['max_samples'],
        max_seconds=b['max_seconds'], world_size=b['reference_world_size'],
        window_samples=b['window_samples'], seed=cfg['seed'])
    groups = Counter()
    frames = padded = updates = 0
    for window in range(args.windows):
        for batch in sampler.window(window):
            updates += 1
            padded += max(row[0] for row in batch)*len(batch)
            for _, source, index in batch:
                language = specs[source]['language']
                groups[language if language in ('en', 'zh') else 'other'] += 1
                frames += math.floor(min(durations[source][index], b['max_seconds'])*24000/256)
    probs = {k: v/sum(groups.values()) for k,v in groups.items()}
    for key, target in [('en', .7), ('zh', .2), ('other', .1)]:
        assert abs(probs[key]-target) < .006
    report = dict(status='ok', language_probabilities=probs, samples=sum(groups.values()),
        effective_updates=updates, mean_global_valid_frames=frames/updates,
        padding_fraction=1-frames/padded, global_frame_cap=b['frames_per_rank']*b['reference_world_size'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)

if __name__ == '__main__':
    main()
