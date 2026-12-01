"""Shared two-stage update plans and reference-frame accounting.

The plan names are intentionally explicit because a production run must make
the Stage 1/Stage 2 exposure choice visible in its command and checkpoint.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'configs' / 'training_step_plans.yaml'
CANONICAL_PLANS = ('20k_40k', '30k_60k', '40k_80k')
ALIASES = {
    'a': '20k_40k',
    '20k40k': '20k_40k',
    '20k+40k': '20k_40k',
    'b': '30k_60k',
    '30k60k': '30k_60k',
    '30k+60k': '30k_60k',
    '40k80k': '40k_80k',
    '40k+80k': '40k_80k',
}


class StepPlanRequired(ValueError):
    """Raised when a non-interactive training run omitted its plan."""


def registry(path: Path | str = REGISTRY) -> dict:
    data = yaml.safe_load(Path(path).read_text()) or {}
    if tuple(data.get('plans', {})) != CANONICAL_PLANS:
        raise ValueError('Step-plan registry must define 20k_40k and 30k_60k')
    reference = data.get('reference', {})
    expected = (reference.get('world_size', 0) * reference.get('frames_per_rank', 0))
    if expected != reference.get('nominal_global_frames_per_update'):
        raise ValueError('Step-plan reference nominal frame budget is inconsistent')
    valid_per_update = reference.get('estimated_valid_frames_per_update')
    for name, plan in data['plans'].items():
        if plan['cumulative_updates'] != plan['stage1_updates'] + plan['stage2_new_updates']:
            raise ValueError(f'Step-plan {name} has inconsistent cumulative updates')
        expected_total = valid_per_update * plan['cumulative_updates']
        if not math.isclose(expected_total, plan['total']['estimated_valid_frames'], rel_tol=0, abs_tol=1e-3):
            raise ValueError(f'Step-plan {name} has inconsistent estimated frame total')
    return data


def normalize_step_plan(value: str | None) -> str:
    if value is None:
        raise StepPlanRequired(
            'Training step plan is required; choose --step-plan 20k_40k '
            '(Stage 1 20k + Stage 2 40k), --step-plan 30k_60k '
            '(Stage 1 30k + Stage 2 60k), or --step-plan 40k_80k '
            '(Stage 1 40k + Stage 2 80k)'
        )
    key = str(value).strip().lower()
    key = ALIASES.get(key, key)
    if key not in CANONICAL_PLANS:
        raise ValueError(
            f'Unknown step plan {value!r}; choose one of {", ".join(CANONICAL_PLANS)}'
        )
    return key


def select_step_plan(value: str | None = None, *, interactive: bool | None = None,
                     input_stream=None, output_stream=None) -> str:
    """Resolve an explicit plan or ask only when stdin is interactive."""
    if value is not None:
        return normalize_step_plan(value)
    input_stream = input_stream or sys.stdin
    output_stream = output_stream or sys.stderr
    if interactive is None:
        interactive = bool(getattr(input_stream, 'isatty', lambda: False)())
    if not interactive:
        raise StepPlanRequired(
            'Training step plan was omitted in a non-interactive environment; '
            'pass --step-plan 20k_40k or --step-plan 30k_60k.'
        )
    output_stream.write(
        '选择训练 step 方案：1) Stage 1 20k + Stage 2 40k；'
        '2) Stage 1 30k + Stage 2 60k。请输入 20k_40k 或 30k_60k: '
    )
    output_stream.flush()
    answer = input_stream.readline().strip()
    return normalize_step_plan(answer)


def plan_details(name: str, *, path: Path | str = REGISTRY) -> dict:
    name = normalize_step_plan(name)
    return copy.deepcopy(registry(path)['plans'][name])


def apply_cfm_plan(cfg: dict, name: str, *, update_targets: bool = True) -> dict:
    """Apply cumulative targets to a two-stage CFM config in place."""
    name = normalize_step_plan(name)
    details = plan_details(name)
    if len(cfg.get('stages', [])) != 2:
        raise ValueError('A step plan requires exactly two CFM stages')
    if update_targets:
        key = 'target_updates' if 'target_updates' in cfg['stages'][0] else 'target_frames'
        if key != 'target_updates':
            raise ValueError('The shared step plans are defined in optimizer updates')
        cfg['stages'][0][key] = details['stage1_updates']
        cfg['stages'][1][key] = details['cumulative_updates']
    cfg['step_plan'] = name
    return cfg


def apply_transfusion_plan(cfg: dict, name: str, *, update_targets: bool = True) -> dict:
    """Apply a cumulative Stage 1/2 target to a Transfusion config in place."""
    name = normalize_step_plan(name)
    details = plan_details(name)
    stage = cfg.get('training_stage', 0)
    if update_targets and stage in (1, 2):
        if stage == 1:
            cfg['optim']['schedule_start_update'] = 0
            cfg['optim']['max_updates'] = details['stage1_updates']
        else:
            cfg['optim']['schedule_start_update'] = details['stage1_updates']
            cfg['optim']['max_updates'] = details['cumulative_updates']
    cfg['step_plan'] = name
    return cfg


def updates_for_nominal_frames(name: str, *, stage: int, world_size: int,
                               frames_per_rank: int) -> int:
    """Return the updates needed to match the reference nominal frame target."""
    if world_size < 1 or frames_per_rank < 1 or stage not in (1, 2):
        raise ValueError('stage, world_size and frames_per_rank must be positive')
    details = plan_details(name)
    target = details['stages'][f'stage{stage}']['nominal_frames']
    return math.ceil(target / (world_size * frames_per_rank))


def frame_exposure(name: str, *, world_size: int, frames_per_rank: int,
                   accumulation: int = 1) -> dict:
    """Describe actual versus canonical frames seen by one optimizer update.

    The named step plans are defined against the canonical eight-rank budget,
    rather than against an arbitrary local batch size.  Keeping this arithmetic
    in one helper lets both CFM and Transfusion reject a run whose update count
    silently represents a different amount of audio.
    """
    if world_size < 1 or frames_per_rank < 1 or accumulation < 1:
        raise ValueError('world_size, frames_per_rank and accumulation must be positive')
    reference = registry()['reference']
    canonical = int(reference['nominal_global_frames_per_update'])
    actual = int(world_size) * int(frames_per_rank) * int(accumulation)
    return {
        'reference_world_size': int(reference['world_size']),
        'reference_frames_per_rank': int(reference['frames_per_rank']),
        'canonical_global_frames_per_update': canonical,
        'actual_global_frames_per_update': actual,
        'ratio_to_canonical': actual / canonical,
        'matches_canonical': actual == canonical,
        'stage1_updates_for_same_exposure': updates_for_nominal_frames(
            name, stage=1, world_size=world_size,
            frames_per_rank=frames_per_rank * accumulation),
        'stage2_new_updates_for_same_exposure': updates_for_nominal_frames(
            name, stage=2, world_size=world_size,
            frames_per_rank=frames_per_rank * accumulation),
    }
