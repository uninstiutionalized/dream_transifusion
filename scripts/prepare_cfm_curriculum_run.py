#!/usr/bin/env python3
"""Create an immutable source/config snapshot for an independent CFM run."""
import argparse
import json
import hashlib
from pathlib import Path
import shutil
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enhance_cfm.train import load_config
from enhance_cfm.step_plans import apply_cfm_plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/sense_cfm_ascend/emilia_mls_two_stage_8npu.yaml')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--step-plan', help='Record/apply 20k_40k or 30k_60k in the snapshot')
    p.add_argument('--set', nargs='*', default=[])
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.step_plan:
        apply_cfm_plan(cfg, args.step_plan)
    for assignment in args.set:
        key, value = assignment.split('=',1)
        target = cfg
        parts = key.split('.')
        for part in parts[:-1]:
            target = target[part]
        if parts[-1] not in target:
            raise KeyError(key)
        target[parts[-1]] = yaml.safe_load(value)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = out/'source'
    source.mkdir()
    # Only source files, never audio, weights, .git, or previous experiment output.
    for package in ('enhance_cfm', 'online_degrade_pairs'):
        shutil.copytree(ROOT/package, source/package, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (source/'configs').mkdir()
    shutil.copy2(ROOT/'configs'/'training_step_plans.yaml', source/'configs'/'training_step_plans.yaml')
    (source/'enhance_transfusion').mkdir()
    for name in ('__init__.py','batching.py'):
        shutil.copy2(ROOT/'enhance_transfusion'/name, source/'enhance_transfusion'/name)
    original_sense = Path(cfg['sense_src'])/'sense'
    for path in original_sense.rglob('*.py'):
        if '__pycache__' in path.parts:
            continue
        dest = source/'sense_src'/'sense'/path.relative_to(original_sense)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path,dest)
    cfg['sense_src'] = str(source/'sense_src')
    for stage in cfg['stages']:
        dest = source/f"degradation_{stage['name']}.yaml"
        shutil.copy2(stage['degradation'],dest)
        stage['degradation'] = str(dest)
    dest = source/'data_recipe.yaml'
    shutil.copy2(cfg['data']['recipe'],dest)
    cfg['data']['recipe'] = str(dest)
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    checksums = {str(path.relative_to(source)):hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in source.rglob('*') if path.is_file()}
    (out/'source_sha256.json').write_text(json.dumps(checksums,indent=2)+'\n')
    print(json.dumps(dict(output=str(out), config=str(out/'config.yaml'), source=str(source),
        world_size=cfg['world_size'], frames_per_rank=cfg['batch']['frames_per_rank'],
        step_plan=cfg.get('step_plan'),
        max_samples=cfg['batch']['max_samples'], stages=cfg['stages'],
        cond_drop_prob=cfg['cfm']['cond_drop_prob'], cfg_strength='not applicable: training',
        wandb=cfg['wandb']),indent=2))


if __name__ == '__main__':
    main()
