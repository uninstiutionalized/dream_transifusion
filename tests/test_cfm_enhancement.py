import os
from pathlib import Path
import subprocess
import sys

import soundfile as sf
import torch
from torch import nn
from omegaconf import OmegaConf

from sense.data.degradation import OnlineDegrader, WeightedAudioPool
from sense.data.online_dataset import FileAudioSource, create_online_dataloader
from sense.model.cfm import CFM
from sense.model.checkpoint import load_pretrained_cfm


class CaptureTransformer(nn.Module):
    dim = 8

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.last = None

    def forward(self, **kwargs):
        self.last = kwargs
        return torch.zeros_like(kwargs["x"]) + self.anchor


class IdentityMel(nn.Identity):
    n_mel_channels = 3


def test_dedicated_conditioning_hides_clean_and_keeps_noisy():
    transformer = CaptureTransformer()
    model = CFM(
        transformer,
        mel_spec_module=IdentityMel(),
        num_channels=3,
        frac_lengths_mask=(1.0, 1.0),
        frac_lengths_mask_noisy=(0.0, 0.0),
        audio_drop_prob=0.0,
        cond_drop_prob=0.0,
    )
    clean = torch.randn(2, 8, 3)
    noisy = torch.randn(2, 8, 3)
    loss, condition, _ = model(clean, noisy, torch.ones(2, 4, dtype=torch.long), lens=torch.tensor([6, 5]))
    assert torch.isfinite(loss)
    assert torch.count_nonzero(condition) == 0
    assert torch.equal(transformer.last["cond_noisy"][0, :6], noisy[0, :6])
    assert torch.equal(transformer.last["cond_noisy"][1, :5], noisy[1, :5])
    assert torch.count_nonzero(transformer.last["cond_noisy"][0, 6:]) == 0
    assert torch.count_nonzero(transformer.last["cond_noisy"][1, 5:]) == 0
    assert transformer.last["drop_noisy_audio_cond"] is False
    assert transformer.last["mask"].tolist() == [[True] * 6 + [False] * 2, [True] * 5 + [False] * 3]


def _write_wav(path: Path, sample_rate: int):
    sf.write(str(path), torch.zeros(sample_rate // 10).numpy(), sample_rate)


def test_original_sample_rate_filter_runs_before_resampling(tmp_path):
    _write_wav(tmp_path / "low.wav", 16_000)
    _write_wav(tmp_path / "ok.wav", 24_000)
    source = FileAudioSource(
        {"name": "test", "type": "files", "paths": [str(tmp_path / "*.wav")], "weight": 1.0},
        tmp_path,
        sample_rate=24_000,
        sample_size=2_400,
        min_original_sample_rate=24_000,
        variable_length=False,
    )
    assert [path.name for path in source.files] == ["ok.wav"]
    assert source.rejected_low_sr == 1
    assert source.sample()["metadata"]["original_sample_rate"] == 24_000


def test_identity_degradation_preserves_shape(tmp_path):
    config = tmp_path / "identity.yaml"
    config.write_text(
        "scenarios:\n  identity:\n    probability: 1.0\n    difficulty_weights: {none: 1.0}\n    variants: [{weight: 1.0, effects: []}]\n"
        "effect_parameters: {}\n",
        encoding="utf-8",
    )
    empty = WeightedAudioPool([], 24_000)
    degrader = OnlineDegrader(config, 24_000, empty, empty)
    clean = torch.randn(1, 2400).clamp(-1, 1)
    degraded, info = degrader(clean, return_info=True)
    assert degraded.shape == clean.shape
    assert info["scenario"] == "identity"
    assert info["applied"] == []


def test_pretrained_ema_checkpoint_initialization(tmp_path):
    source = nn.Linear(3, 2)
    checkpoint = {
        "ema_model_state_dict": {
            "initted": torch.tensor(True),
            "step": torch.tensor(10),
            "ema_model.weight": source.weight.detach().clone(),
            "ema_model.bias": source.bias.detach().clone(),
        }
    }
    path = tmp_path / "model.pt"
    torch.save(checkpoint, path)
    target = nn.Linear(3, 2)
    load_pretrained_cfm(target, path)
    assert torch.equal(target.weight, source.weight)
    assert torch.equal(target.bias, source.bias)


def test_online_loader_uses_weighted_schema(tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _write_wav(audio_dir / "a.wav", 24_000)
    data_config = tmp_path / "data.yaml"
    data_config.write_text(
        f"root: {tmp_path}\nsamples_per_epoch: 4\n"
        "clean_sources:\n"
        "  - {name: clean, type: files, paths: [audio/*.wav], weight: 2.0, original_sample_rate: 24000}\n"
        "noise_sources: []\nrir_sources: []\n",
        encoding="utf-8",
    )
    degradation = tmp_path / "degradation.yaml"
    degradation.write_text(
        "scenarios:\n  identity:\n    probability: 1.0\n    difficulty_weights: {none: 1.0}\n    variants: [{weight: 1.0, effects: []}]\n"
        "effect_parameters: {}\n",
        encoding="utf-8",
    )
    loader = create_online_dataloader(
        data_config,
        degradation,
        sample_rate=24_000,
        min_original_sample_rate=24_000,
        seconds=0.1,
        batch_size=2,
        num_workers=0,
    )
    batch = next(iter(loader))
    assert batch["clean"].shape == (2, 1, 2400)
    assert torch.equal(batch["clean"], batch["degraded"])
    assert batch["valid_lengths"].tolist() == [2400, 2400]


def test_unified_degradation_policy_is_normalized_and_contains_hard_cases():
    path = Path(__file__).parents[1] / "src/sense/configs/degradation/v2_unified.yaml"
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    assert abs(sum(item["probability"] for item in config["scenarios"].values()) - 1.0) < 1e-8
    assert config["scenarios"]["identity"]["probability"] == 0.10
    assert config["scenarios"]["hard_compound"]["probability"] == 0.04
    for name in ("environmental", "device", "communication"):
        assert config["scenarios"][name]["difficulty_weights"]["hard"] > 0
        assert abs(sum(item["weight"] for item in config["scenarios"][name]["variants"]) - 1.0) < 1e-8


def test_console_logging_captures_stdout_and_stderr_per_rank(tmp_path):
    env = os.environ.copy()
    env["RANK"] = "1"
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from sense.train.console_logging import enable_console_file_logging; "
                f"enable_console_file_logging({str(tmp_path)!r}); "
                "print('stdout message'); "
                "print('stderr message', file=sys.stderr)"
            ),
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    log = (tmp_path / "console_rank_1.log").read_text(encoding="utf-8")
    assert "stdout message" in log
    assert "stderr message" in log
