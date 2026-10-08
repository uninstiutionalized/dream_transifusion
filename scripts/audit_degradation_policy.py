#!/usr/bin/env python3
"""Sample a V2 policy without loading audio or model dependencies."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from online_degrade_pairs.degradation_policy_v2 import KNOWN_EFFECTS, DegradationPolicyV2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--num-samples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--original-sample-rate", type=int, default=24000)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def normalized(counter: Counter, total: int) -> dict[str, float]:
    return {str(key): value / max(1, total) for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    random.seed(args.seed)
    policy = DegradationPolicyV2.from_yaml(args.config, seed=args.seed, deterministic=False)
    scenarios: Counter = Counter()
    difficulties: Counter = Counter()
    effects: Counter = Counter()
    scenario_effects: dict[str, Counter] = {}
    effect_counts: Counter = Counter()
    snr_bins: Counter = Counter()
    packet_bins: Counter = Counter()
    invalid = []

    for index in range(args.num_samples):
        plan = policy.sample_plan(
            available_effects=set(KNOWN_EFFECTS),
            original_sample_rate=args.original_sample_rate,
            sample_rate=args.sample_rate,
            sample_key=str(index),
        )
        scenarios[plan.scenario] += 1
        difficulties[plan.difficulty] += 1
        effect_counts[len(plan.effects)] += 1
        effects.update(plan.effects)
        scenario_effects.setdefault(plan.scenario, Counter()).update(plan.effects)
        snr = plan.parameters.get("snr_db")
        if snr is not None:
            lower = int(float(snr) // 5) * 5
            snr_bins[f"[{lower},{lower + 5})"] += 1
        packet_rate = plan.parameters.get("packet_loss_rate")
        if packet_rate is not None:
            percent = float(packet_rate) * 100.0
            lower = int(percent // 5) * 5
            packet_bins[f"[{lower},{lower + 5})%"] += 1
        bandwidth = set(plan.effects) & {"lowpass", "downsample", "codec"}
        if len(bandwidth) > 1:
            invalid.append({"reason": "multiple_bandwidth_effects", "plan": plan.to_dict()})

    summary = {
        "config": str(Path(args.config).resolve()),
        "num_samples": args.num_samples,
        "scenario_fraction": normalized(scenarios, args.num_samples),
        "difficulty_fraction": normalized(difficulties, args.num_samples),
        "effect_fraction": normalized(effects, args.num_samples),
        "effect_fraction_within_scenario": {
            scenario: normalized(counter, scenarios[scenario])
            for scenario, counter in sorted(scenario_effects.items())
        },
        "effect_count_fraction": normalized(effect_counts, args.num_samples),
        "snr_bins_fraction_of_all_samples": normalized(snr_bins, args.num_samples),
        "packet_loss_bins_fraction_of_all_samples": normalized(packet_bins, args.num_samples),
        "invalid_plan_count": len(invalid),
        "sample_invalid_plans": invalid[:10],
    }
    rendered = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
