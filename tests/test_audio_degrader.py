import random

import torch

from online_degrade_pairs.audio_degrader import AudioDegrader
from online_degrade_pairs.prompt_sampler import DegradationPromptSampler


def _speech(sample_rate: int = 16000, seconds: float = 1.0) -> torch.Tensor:
    time = torch.arange(int(sample_rate * seconds), dtype=torch.float32) / sample_rate
    signal = 0.45 * torch.sin(2 * torch.pi * 220 * time)
    signal += 0.15 * torch.sin(2 * torch.pi * 1800 * time)
    return signal.unsqueeze(0)


def _degrader(**kwargs) -> AudioDegrader:
    defaults = dict(
        sample_rate=16000,
        noise_prob=0.0,
        reverb_prob=0.0,
        clip_prob=0.0,
        lowpass_prob=0.0,
        downsample_prob=0.0,
        dynamic_eq_prob=0.0,
        codec_prob=0.0,
        packet_loss_prob=0.0,
        microphone_prob=0.0,
        normalize_output=False,
    )
    defaults.update(kwargs)
    return AudioDegrader(**defaults)


def test_codec_roundtrip_is_shape_safe_and_recorded():
    clean = _speech()
    degraded, info = _degrader(codec_prob=1.0, codec_profiles=("mulaw_8k",))(clean, return_info=True)
    assert degraded.shape == clean.shape
    assert torch.isfinite(degraded).all()
    assert not torch.equal(degraded, clean)
    assert info["applied"] == ["codec"]
    assert info["codec_profile"] == "mulaw_8k"
    assert info["codec_rate"] == 8000


def test_file_codec_profiles_roundtrip_in_memory():
    clean = _speech()
    for profile in ("mp3_24k", "opus_16k", "vorbis_24k"):
        degraded, info = _degrader(codec_prob=1.0, codec_profiles=(profile,))(clean, return_info=True)
        assert degraded.shape == clean.shape
        assert torch.isfinite(degraded).all()
        assert not torch.equal(degraded, clean)
        assert info["codec_profile"] == profile


def test_packet_loss_creates_bounded_burst_gaps():
    random.seed(7)
    clean = _speech()
    degraded, info = _degrader(
        packet_loss_prob=1.0,
        packet_loss_rate_range=(0.1, 0.1),
        packet_duration_ms=20,
        packet_max_burst=4,
        packet_fade_ms=1.0,
    )(clean, return_info=True)
    assert degraded.shape == clean.shape
    assert info["applied"] == ["packet_loss"]
    assert 0.08 <= info["packet_loss_rate"] <= 0.12
    assert info["packet_loss_packets"] > 0
    assert info["packet_loss_spans"]
    assert int((degraded == 0).sum()) > 0


def test_microphone_response_is_finite_and_recorded():
    random.seed(11)
    clean = _speech()
    degraded, info = _degrader(
        microphone_prob=1.0,
        microphone_highpass_cutoffs=(150,),
        microphone_lowpass_cutoffs=(3500,),
    )(clean, return_info=True)
    assert degraded.shape == clean.shape
    assert torch.isfinite(degraded).all()
    assert not torch.allclose(degraded, clean)
    assert info["applied"] == ["microphone"]
    assert info["microphone_highpass_hz"] == 150
    assert info["microphone_lowpass_hz"] == 3500


def test_max_degradations_does_not_starve_late_effects():
    clean = _speech(seconds=0.1)
    degrader = _degrader(
        clip_prob=1.0,
        lowpass_prob=1.0,
        downsample_prob=1.0,
        dynamic_eq_prob=1.0,
        codec_prob=1.0,
        packet_loss_prob=1.0,
        microphone_prob=1.0,
        max_degradations=2,
    )
    observed = set()
    for seed in range(50):
        random.seed(seed)
        _, info = degrader(clean, return_info=True)
        assert len(info["applied"]) == 2
        observed.update(info["applied"])
    assert {"codec", "packet_loss", "microphone"}.issubset(observed)


def test_new_effects_receive_specific_prompts():
    sampler = DegradationPromptSampler(
        prompt_dropout=0.0,
        generic_prob=0.0,
        alt_prompt_prob=0.0,
        professional_prompt_prob=0.0,
        scene_prompt_prob=0.0,
    )
    cases = (
        ({"applied": ["codec"], "codec_profile": "mulaw_8k"}, "codec"),
        ({"applied": ["packet_loss"], "packet_loss_rate": 0.1}, "packet_loss"),
        ({"applied": ["microphone"], "microphone_lowpass_hz": 3500}, "microphone"),
    )
    for info, expected_key in cases:
        metadata = sampler.sample(info, return_metadata=True)
        assert metadata["prompt_key"] == expected_key
        assert metadata["prompt"]


def test_bandwidth_degrades_skipped_when_original_sr_below_train_rate():
    clean = _speech(sample_rate=24000, seconds=0.2)
    degrader = _degrader(
        sample_rate=24000,
        lowpass_prob=1.0,
        downsample_prob=1.0,
        clip_prob=1.0,
    )
    for seed in range(20):
        random.seed(seed)
        _, info = degrader(clean, return_info=True, original_sample_rate=16000)
        assert info["sr_bandwidth_degrade_allowed"] is False
        assert "lowpass" not in info["applied"]
        assert "downsample" not in info["applied"]
        assert info["applied"] == ["clip"]


def test_bandwidth_degrades_allowed_when_original_sr_native_or_higher():
    clean = _speech(sample_rate=24000, seconds=0.2)
    degrader = _degrader(
        sample_rate=24000,
        lowpass_prob=1.0,
        downsample_prob=0.0,
        clip_prob=0.0,
    )
    random.seed(0)
    _, info_native = degrader(clean, return_info=True, original_sample_rate=24000)
    assert info_native["sr_bandwidth_degrade_allowed"] is True
    assert info_native["applied"] == ["lowpass"]

    random.seed(0)
    _, info_high = degrader(clean, return_info=True, original_sample_rate=48000)
    assert info_high["sr_bandwidth_degrade_allowed"] is True
    assert info_high["applied"] == ["lowpass"]


def test_combined_new_effects_use_multi_prompt():
    sampler = DegradationPromptSampler(
        prompt_dropout=0.0,
        generic_prob=0.0,
        alt_prompt_prob=0.0,
        professional_prompt_prob=0.0,
        scene_prompt_prob=0.0,
    )
    metadata = sampler.sample(
        {"applied": ["microphone", "codec"], "codec_profile": "mulaw_16k"},
        return_metadata=True,
    )
    assert metadata["prompt_key"] == "multi"
    assert "multiple degradations" not in metadata["prompt_context"]["multi_effects"]
