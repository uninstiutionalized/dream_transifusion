import random
from collections import Counter
from pathlib import Path

import soundfile as sf
import torch

from online_degrade_pairs.audio_degrader_v2 import AudioDegraderV2
from online_degrade_pairs.degradation_policy_v2 import KNOWN_EFFECTS, DegradationPolicyV2
from online_degrade_pairs.pair_collator import PairCollator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE1 = PROJECT_ROOT / "configs" / "degradation" / "v2_stage1_balanced.yaml"
STAGE2 = PROJECT_ROOT / "configs" / "degradation" / "v2_stage2_hard.yaml"


def _identity_policy(*, deterministic: bool = True) -> DegradationPolicyV2:
    return DegradationPolicyV2(
        {
            "version": 2,
            "scenarios": {
                "identity": {
                    "probability": 1.0,
                    "difficulty_weights": {"none": 1.0},
                    "variants": [{"weight": 1.0, "effects": []}],
                }
            },
            "effect_parameters": {},
        },
        seed=7,
        deterministic=deterministic,
    )


def _noise_policy(*, deterministic: bool = True) -> DegradationPolicyV2:
    return DegradationPolicyV2(
        {
            "version": 2,
            "scenarios": {
                "environmental": {
                    "probability": 1.0,
                    "difficulty_weights": {"easy": 1.0},
                    "variants": [{"weight": 1.0, "effects": ["noise"]}],
                }
            },
            "effect_parameters": {
                "snr_db": {"easy": [{"min": 10.0, "max": 10.0, "weight": 1.0}]}
            },
        },
        seed=7,
        deterministic=deterministic,
    )


def _communication_policy() -> DegradationPolicyV2:
    return DegradationPolicyV2(
        {
            "version": 2,
            "scenarios": {
                "communication": {
                    "probability": 1.0,
                    "difficulty_weights": {"medium": 1.0},
                    "variants": [{"weight": 1.0, "effects": ["codec", "packet_loss"]}],
                }
            },
            "effect_parameters": {
                "codec_profiles": {"medium": ["mulaw_8k"]},
                "packet_loss": {"medium": {"min": 0.10, "max": 0.10, "max_burst": 4}},
            },
        },
        seed=9,
        deterministic=True,
    )


def test_stage_policies_are_valid_and_sample_legal_plans():
    for path in (STAGE1, STAGE2):
        random.seed(13)
        policy = DegradationPolicyV2.from_yaml(path)
        for _ in range(5000):
            plan = policy.sample_plan(
                available_effects=set(KNOWN_EFFECTS),
                original_sample_rate=24000,
                sample_rate=24000,
            )
            assert len(set(plan.effects) & {"lowpass", "downsample", "codec"}) <= 1
            if plan.parameters.get("snr_db", 99.0) < 0 and "packet_loss" in plan.effects:
                assert plan.parameters["packet_loss_rate"] <= 0.05


def test_stage1_scenario_distribution_matches_config():
    random.seed(19)
    policy = DegradationPolicyV2.from_yaml(STAGE1)
    counts = Counter(
        policy.sample_plan(available_effects=set(KNOWN_EFFECTS)).scenario
        for _ in range(20000)
    )
    expected = {"identity": 0.12, "environmental": 0.53, "device": 0.25, "communication": 0.10}
    for name, probability in expected.items():
        assert abs(counts[name] / 20000 - probability) < 0.02


def test_low_sample_rate_gates_bandwidth_effects():
    random.seed(23)
    policy = DegradationPolicyV2.from_yaml(STAGE2)
    for _ in range(3000):
        plan = policy.sample_plan(
            available_effects=set(KNOWN_EFFECTS),
            original_sample_rate=16000,
            sample_rate=24000,
        )
        assert "lowpass" not in plan.effects
        assert "downsample" not in plan.effects


def test_deterministic_plan_is_stable_per_sample_key():
    policy = DegradationPolicyV2.from_yaml(STAGE2, seed=42, deterministic=True)
    first = policy.sample_plan(available_effects=set(KNOWN_EFFECTS), sample_key="sample-a")
    second = policy.sample_plan(available_effects=set(KNOWN_EFFECTS), sample_key="sample-a")
    other = policy.sample_plan(available_effects=set(KNOWN_EFFECTS), sample_key="sample-b")
    assert first == second
    assert first.seed != other.seed


def test_identity_degrader_preserves_waveform():
    degrader = AudioDegraderV2(policy=_identity_policy(), sample_rate=16000, normalize_output=False)
    clean = torch.linspace(-0.5, 0.5, 1600).unsqueeze(0)
    degraded, info = degrader(clean, return_info=True, sample_key="identity")
    assert torch.equal(degraded, clean)
    assert info["applied"] == []
    assert info["scenario"] == "identity"
    assert info["pipeline_version"] == "v2"


def test_deterministic_noise_degradation_is_reproducible(tmp_path):
    sample_rate = 16000
    time = torch.arange(sample_rate, dtype=torch.float32) / sample_rate
    noise = (0.2 * torch.sin(2 * torch.pi * 997 * time)).numpy()
    sf.write(str(tmp_path / "noise.wav"), noise, sample_rate)
    degrader = AudioDegraderV2(
        policy=_noise_policy(),
        sample_rate=sample_rate,
        noise_paths=tmp_path,
        normalize_output=False,
    )
    clean = (0.4 * torch.sin(2 * torch.pi * 220 * time)).unsqueeze(0)
    first, first_info = degrader(clean, return_info=True, sample_key="same")
    second, second_info = degrader(clean, return_info=True, sample_key="same")
    assert torch.equal(first, second)
    assert first_info["degradation_plan"] == second_info["degradation_plan"]
    assert first_info["snr_db"] == 10.0
    assert not torch.equal(first, clean)


def test_frozen_v2_collator_also_freezes_prompt_sampling():
    class RandomPromptSampler:
        def sample(self, degrade_info, return_metadata=False):
            value = random.random()
            return {"prompt": f"prompt-{value}", "draw": value}

    collator = PairCollator(
        AudioDegraderV2(policy=_identity_policy(), sample_rate=16000, normalize_output=False),
        prompt_sampler=RandomPromptSampler(),
    )
    sample = {
        "clean": torch.zeros(1, 800),
        "metadata": {
            "path": "/validation/example.wav",
            "sample_offset": 0,
            "valid_length": 800,
            "original_sample_rate": 16000,
        },
    }
    first = collator([sample])
    second = collator([sample])
    assert first["prompt"] == second["prompt"]
    assert first["prompt_metadata"] == second["prompt_metadata"]


def test_v2_executes_codec_and_packet_plan_without_file_codec_dependencies():
    degrader = AudioDegraderV2(
        policy=_communication_policy(),
        sample_rate=16000,
        normalize_output=False,
    )
    clean = torch.full((1, 16000), 0.25)
    degraded, info = degrader(clean, return_info=True, sample_key="communication")
    assert info["applied"] == ["codec", "packet_loss"]
    assert info["codec_profile"] == "mulaw_8k"
    assert 0.08 <= info["packet_loss_rate"] <= 0.12
    assert int((degraded == 0).sum()) > 0
    assert degraded.shape == clean.shape
    assert torch.isfinite(degraded).all()
