#!/usr/bin/env python3
"""Queue retained 10k checkpoints of the five active model families."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from urgent_validation.queue import enqueue, read

RUNS = [
    ('cfm', 'cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111'),
    ('cfm', 'cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111'),
    ('cfm', 'cfm_emilia_longcat_noisy_official_22x1024_10s_40k80k_4npu_20261112'),
    ('continuous', 'native_latent_cfm_joint_20k40k'),
    ('continuous', 'ctc_latent_cfm_20k40k_canonical_20261125'),
]


def candidates():
    import yaml
    rows = []
    for family, name in RUNS:
        root = ROOT/'runs'/name
        paths = list(root.glob('model_*.pt')) if family == 'cfm' else list(root.glob('stage[12]/model_*.pt'))
        for checkpoint in paths:
            suffix = checkpoint.stem.removeprefix('model_')
            if not suffix.isdigit() or int(suffix) == 0 or int(suffix) % 10000:
                continue
            if family == 'cfm':
                config = root/'resolved_config.yaml'
                if not config.exists():
                    config = root/'config.yaml'
                cfg = yaml.safe_load(config.read_text())
            else:
                cfg = read(checkpoint.parent/'config.json')
            rows.append((int(suffix), name, family, checkpoint, cfg))
    # Exercise the three different model adapters first; then fill each 10k
    # milestone across all families before moving to the next milestone.
    priority = {name: index for index, name in enumerate([
        RUNS[0][1], RUNS[3][1], RUNS[4][1], RUNS[1][1], RUNS[2][1]])}
    return sorted(rows, key=lambda row: (row[0], priority[row[1]]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--enqueue', action='store_true')
    args = p.parse_args()
    rows = candidates()
    for update, name, family, checkpoint, cfg in rows:
        print(update, name, checkpoint)
        if args.enqueue:
            enqueue(checkpoint, update, family, cfg)
    print(f'{len(rows)} retained checkpoints'+(' queued' if args.enqueue else ' (preview only)'))


if __name__ == '__main__':
    main()
