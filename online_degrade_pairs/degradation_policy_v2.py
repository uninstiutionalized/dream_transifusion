from __future__ import annotations

import hashlib
import random
import copy
from pathlib import Path
from typing import Any, Mapping, Sequence

from .degradation_plan import DegradationPlan


EFFECT_ORDER = (
    "dynamic_eq",
    "reverb",
    "noise",
    "microphone",
    "clip",
    "lowpass",
    "downsample",
    "codec",
    "packet_loss",
)
KNOWN_EFFECTS = frozenset(EFFECT_ORDER)


def load_degradation_policy(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("V2 degradation configs require pyyaml") from exc
    policy_path = Path(path).expanduser()
    with policy_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"V2 degradation config must be a mapping: {policy_path}")
    loaded["_config_path"] = str(policy_path.resolve())
    return loaded


def _weighted_choice(rng: random.Random, items: Sequence[tuple[Any, float]]) -> Any:
    if not items:
        raise ValueError("Cannot sample from an empty weighted collection")
    total = sum(float(weight) for _, weight in items)
    if total <= 0:
        raise ValueError("Weighted collection must have positive total weight")
    ticket = rng.random() * total
    cumulative = 0.0
    for item, weight in items:
        cumulative += float(weight)
        if ticket <= cumulative:
            return item
    return items[-1][0]


def _weighted_mapping_choice(rng: random.Random, values: Mapping[str, Any]) -> str:
    return str(_weighted_choice(rng, [(key, float(weight)) for key, weight in values.items()]))


class DegradationPolicyV2:
    """Sample legal, scene-based degradation plans from a YAML policy."""

    def __init__(self, config: Mapping[str, Any], *, seed: int = 42, deterministic: bool = False) -> None:
        self.config = copy.deepcopy(dict(config))
        self.seed = int(seed)
        self.deterministic = bool(deterministic)
        self.config_path = self.config.get("_config_path")
        self.scenarios = self.config.get("scenarios")
        self.effect_parameters = self.config.get("effect_parameters", {})
        self._validate()

    def restrict_codec_profiles(self, supported: set[str]) -> set[str]:
        """Remove unavailable file-codec profiles while retaining viable fallbacks."""
        configured = self.effect_parameters.get("codec_profiles", {})
        if not isinstance(configured, Mapping):
            return set()
        removed: set[str] = set()
        for difficulty, profiles in configured.items():
            filtered = [str(profile) for profile in profiles if str(profile) in supported]
            removed.update(str(profile) for profile in profiles if str(profile) not in supported)
            if not filtered:
                raise RuntimeError(
                    f"No supported codec profiles remain for V2 difficulty {difficulty!r}; "
                    f"configured={list(profiles)}"
                )
            configured[difficulty] = filtered
        return removed

    @classmethod
    def from_yaml(cls, path: str | Path, *, seed: int = 42, deterministic: bool = False) -> "DegradationPolicyV2":
        return cls(load_degradation_policy(path), seed=seed, deterministic=deterministic)

    def _validate(self) -> None:
        if int(self.config.get("version", 0)) != 2:
            raise ValueError("V2 degradation policy requires version: 2")
        if not isinstance(self.scenarios, Mapping) or not self.scenarios:
            raise ValueError("V2 degradation policy requires a non-empty scenarios mapping")
        probability_sum = 0.0
        for name, raw in self.scenarios.items():
            if not isinstance(raw, Mapping):
                raise ValueError(f"Scenario {name!r} must be a mapping")
            probability = float(raw.get("probability", 0.0))
            if probability < 0:
                raise ValueError(f"Scenario {name!r} probability must be non-negative")
            probability_sum += probability
            difficulties = raw.get("difficulty_weights", {"none": 1.0})
            if not isinstance(difficulties, Mapping) or sum(float(v) for v in difficulties.values()) <= 0:
                raise ValueError(f"Scenario {name!r} has invalid difficulty_weights")
            variants = raw.get("variants", [])
            if not isinstance(variants, list) or not variants:
                raise ValueError(f"Scenario {name!r} requires at least one variant")
            for variant in variants:
                if not isinstance(variant, Mapping):
                    raise ValueError(f"Scenario {name!r} variant must be a mapping")
                effects = variant.get("effects", [])
                unknown = set(effects) - KNOWN_EFFECTS
                if unknown:
                    raise ValueError(f"Scenario {name!r} uses unknown effects: {sorted(unknown)}")
                if float(variant.get("weight", 0.0)) <= 0:
                    raise ValueError(f"Scenario {name!r} variant weight must be positive")
                bandwidth = set(effects) & {"lowpass", "downsample", "codec"}
                if len(bandwidth) > 1:
                    raise ValueError(
                        f"Scenario {name!r} variant contains redundant bandwidth effects: {sorted(bandwidth)}"
                    )
                for difficulty in difficulties:
                    for effect, parameter_key in (
                        ("noise", "snr_db"),
                        ("clip", "clip_bound"),
                        ("lowpass", "lowpass_cutoffs"),
                        ("downsample", "downsample_rates"),
                        ("codec", "codec_profiles"),
                        ("packet_loss", "packet_loss"),
                    ):
                        if effect in effects and difficulty not in self.effect_parameters.get(parameter_key, {}):
                            raise ValueError(
                                f"Scenario {name!r} difficulty {difficulty!r} is missing "
                                f"effect_parameters.{parameter_key}"
                            )
        if abs(probability_sum - 1.0) > 1e-6:
            raise ValueError(f"Scenario probabilities must sum to 1.0, got {probability_sum}")

    def _plan_seed(self, sample_key: str | None) -> int:
        if not self.deterministic:
            return random.getrandbits(63)
        if not sample_key:
            raise ValueError("Deterministic V2 degradation requires a stable sample_key")
        digest = hashlib.blake2b(
            f"{self.seed}|{sample_key}".encode("utf-8"), digest_size=8
        ).digest()
        return int.from_bytes(digest, byteorder="big", signed=False) & ((1 << 63) - 1)

    def sample_plan(
        self,
        *,
        available_effects: set[str] | frozenset[str] = KNOWN_EFFECTS,
        original_sample_rate: int | None = None,
        sample_rate: int | None = None,
        sample_key: str | None = None,
    ) -> DegradationPlan:
        plan_seed = self._plan_seed(sample_key)
        rng = random.Random(plan_seed)
        available = set(available_effects)
        if original_sample_rate is not None and sample_rate is not None and original_sample_rate < sample_rate:
            available.difference_update({"lowpass", "downsample"})

        scenario = _weighted_choice(
            rng,
            [(name, float(raw["probability"])) for name, raw in self.scenarios.items()],
        )
        scenario_config = self.scenarios[scenario]
        viable_variants = []
        for variant in scenario_config["variants"]:
            effects = tuple(str(effect) for effect in variant.get("effects", []))
            if set(effects).issubset(available):
                viable_variants.append((variant, float(variant["weight"])))
        if not viable_variants:
            missing = sorted(
                set().union(*(set(v.get("effects", [])) for v in scenario_config["variants"])) - available
            )
            raise RuntimeError(
                f"No viable V2 variant for scenario {scenario!r}; unavailable effects: {missing}"
            )
        variant = _weighted_choice(rng, viable_variants)
        difficulty = _weighted_mapping_choice(rng, scenario_config.get("difficulty_weights", {"none": 1.0}))
        ordered_effects = tuple(effect for effect in EFFECT_ORDER if effect in set(variant.get("effects", [])))
        parameters = self._sample_parameters(rng, ordered_effects, difficulty)
        self._enforce_safety_constraints(ordered_effects, parameters)
        return DegradationPlan(
            pipeline_version="v2",
            scenario=str(scenario),
            difficulty=difficulty,
            effects=ordered_effects,
            parameters=parameters,
            seed=plan_seed,
        )

    def _sample_parameters(
        self,
        rng: random.Random,
        effects: tuple[str, ...],
        difficulty: str,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if "noise" in effects:
            ranges = self.effect_parameters["snr_db"][difficulty]
            selected = _weighted_choice(
                rng,
                [(item, float(item.get("weight", 1.0))) for item in ranges],
            )
            params["snr_db"] = rng.uniform(float(selected["min"]), float(selected["max"]))
        if "clip" in effects:
            bounds = self.effect_parameters["clip_bound"][difficulty]
            params["clip_bound"] = rng.uniform(float(bounds[0]), float(bounds[1]))
        if "lowpass" in effects:
            params["lowpass_cutoff"] = int(rng.choice(self.effect_parameters["lowpass_cutoffs"][difficulty]))
        if "downsample" in effects:
            params["downsample_rate"] = int(rng.choice(self.effect_parameters["downsample_rates"][difficulty]))
        if "codec" in effects:
            params["codec_profile"] = str(rng.choice(self.effect_parameters["codec_profiles"][difficulty]))
        if "packet_loss" in effects:
            packet = self.effect_parameters["packet_loss"][difficulty]
            params["packet_loss_rate"] = rng.uniform(float(packet["min"]), float(packet["max"]))
            params["packet_max_burst"] = int(packet["max_burst"])
        return params

    @staticmethod
    def _enforce_safety_constraints(effects: tuple[str, ...], params: dict[str, Any]) -> None:
        adjustments = []
        if "noise" in effects and "packet_loss" in effects:
            if float(params.get("snr_db", 99.0)) < 0.0 and float(params.get("packet_loss_rate", 0.0)) > 0.05:
                params["packet_loss_rate"] = 0.05
                params["packet_max_burst"] = min(2, int(params.get("packet_max_burst", 2)))
                adjustments.append("limited_packet_loss_for_negative_snr")
        if adjustments:
            params["safety_adjustments"] = adjustments
