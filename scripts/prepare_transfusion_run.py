#!/usr/bin/env python3
"""Freeze Transfusion code/configs before submitting an isolated experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enhance_transfusion.config import load_config, validate
from enhance_cfm.step_plans import apply_transfusion_plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--reference-world-size', type=int, default=8)
    p.add_argument('--smoke-updates', type=int, default=0)
    p.add_argument('--step-plan', help='Record/apply 20k_40k or 30k_60k in the snapshot')
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = out / 'source'
    source.mkdir()
    for package in ('enhance_transfusion', 'enhance_cfm', 'enhance_dream',
                    'online_degrade_pairs', 'third_party', 'tests'):
        shutil.copytree(ROOT/package, source/package,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
    (source/'scripts').mkdir()
    for name in ('train_transfusion_two_stage.py', 'verify_transfusion_batching.py',
                 'verify_transfusion_data.py'):
        shutil.copy2(ROOT/'scripts'/name, source/'scripts'/name)
    shutil.copytree(ROOT/'configs', source/'configs')
    for stage in (1,2):
        cfg = load_config(ROOT/f'configs/transfusion/qwen3_06b_prefix_10s_stage{stage}.yaml')
        if args.step_plan:
            apply_transfusion_plan(cfg, args.step_plan)
        cfg['output_dir'] = str(out/f'stage{stage}')
        cfg['batch']['reference_world_size'] = args.reference_world_size
        if args.smoke_updates:
            cfg['optim']['max_updates'] = args.smoke_updates*stage
            cfg['optim']['schedule_start_update'] = args.smoke_updates*(stage-1)
            cfg['runtime']['valid_every'] = args.smoke_updates
            cfg['runtime']['save_every'] = args.smoke_updates
        recipe = source/'configs/data/archive/emilia_mls_ovrl340_duration_lang721.yaml'
        cfg['data']['config'] = str(recipe)
        cfg['data']['degradation'] = str(source/cfg['data']['degradation'])
        validate(cfg)
        (out/f'stage{stage}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    sums = {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source.rglob('*') if path.is_file()}
    (out/'source_sha256.json').write_text(json.dumps(sums, indent=2)+'\n')
    print(str(out))


if __name__ == '__main__':
    main()
