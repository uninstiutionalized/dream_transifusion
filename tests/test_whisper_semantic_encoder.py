from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import enhance_dream.condition_encoder as condition_encoder
from enhance_dream.condition_encoder import FusionConditionEncoder, WhisperSemanticEncoder


class _FakeWhisperBlock(nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pattern = torch.arange(x.shape[-1], device=x.device, dtype=x.dtype)
        return x + self.scale.to(dtype=x.dtype) * pattern


class _FakeWhisperEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(4, 6, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(6, 6, kernel_size=3, stride=2, padding=1)
        self.blocks = nn.ModuleList([_FakeWhisperBlock(1.0), _FakeWhisperBlock(2.0), _FakeWhisperBlock(3.0)])
        self.ln_post = nn.LayerNorm(6)
        self.positional_embedding = nn.Parameter(torch.zeros(64, 6))


def _fake_log_mel(audio: torch.Tensor, n_mels: int) -> torch.Tensor:
    mel = F.interpolate(audio.unsqueeze(1), size=max(1, audio.shape[-1] // 2), mode="linear")
    return mel.expand(-1, n_mels, -1)


def _patch_whisper_loader(monkeypatch) -> _FakeWhisperEncoder:
    fake = _FakeWhisperEncoder()
    monkeypatch.setattr(
        condition_encoder,
        "_load_openai_whisper_encoder",
        lambda _path: (fake, _fake_log_mel),
    )
    return fake


def test_whisper_stays_frozen_but_layer_mix_gets_gradient(monkeypatch):
    fake = _patch_whisper_loader(monkeypatch)
    encoder = WhisperSemanticEncoder(
        hidden_size=8,
        whisper_path="fake-large-v3.pt",
        d_model=7,
        layer_weighting=True,
    )
    output = encoder(torch.randn(2, 32), sample_rate=16000, target_len=5)
    assert output.shape == (2, 5, 8)

    output.square().mean().backward()
    assert encoder.layer_mix is not None
    assert encoder.layer_mix.logits.shape == (3,)
    assert encoder.layer_mix.logits.grad is not None
    assert encoder.projector[1].weight.grad is not None
    assert all(param.grad is None and not param.requires_grad for param in fake.parameters())


def test_fusion_condition_encoder_dispatches_to_whisper(monkeypatch):
    _patch_whisper_loader(monkeypatch)
    encoder = FusionConditionEncoder(
        hidden_size=8,
        condition_mode="semantic",
        semantic_backbone="whisper",
        whisper_path="fake-large-v3.pt",
        whisper_layer_weighting=True,
        condition_time_mode="semantic_native",
    )
    output = encoder(torch.randn(1, 40), sample_rate=16000, target_len=99)
    assert output.shape == (1, 10, 8)
    assert isinstance(encoder.semantic_encoder, WhisperSemanticEncoder)


def test_fusion_train_keeps_frozen_whisper_backbone_in_eval(monkeypatch):
    fake = _patch_whisper_loader(monkeypatch)
    encoder = FusionConditionEncoder(
        hidden_size=8,
        condition_mode="semantic",
        semantic_backbone="whisper",
        whisper_path="fake-large-v3.pt",
    )
    encoder.freeze_feature_extractors()
    encoder.train()
    assert encoder.training
    assert not fake.training
    assert encoder.semantic_encoder.projector.training
    encoder.eval()
    assert not encoder.training
    assert not fake.training


def test_openai_whisper_loader_requires_local_checkpoint(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Whisper checkpoint does not exist"):
        condition_encoder._load_openai_whisper_encoder(str(tmp_path / "large-v3.pt"))
