from types import SimpleNamespace

import torch
from torch import nn

import enhance_dream.condition_encoder as condition_encoder
from enhance_dream.condition_encoder import ScalarLayerMix, WavLMSemanticEncoder


def test_scalar_layer_mix_is_normalized_and_trainable():
    mix = ScalarLayerMix(3, init="uniform")
    states = [torch.full((2, 4, 5), float(index)) for index in (1, 2, 3)]
    output = mix(states)
    torch.testing.assert_close(output, torch.full_like(output, 2.0))
    output.square().mean().backward()
    assert mix.logits.grad is not None
    torch.testing.assert_close(mix.normalized_weights().sum(), torch.tensor(1.0))


def test_last_initialization_matches_last_layer():
    mix = ScalarLayerMix(4, init="last")
    states = [torch.full((1, 2, 3), float(index)) for index in range(4)]
    output = mix(states)
    torch.testing.assert_close(output, states[-1], atol=1e-3, rtol=0)


class _FakeHFWavLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(1.0))
        self.config = SimpleNamespace(hidden_size=4, num_hidden_layers=3)

    def forward(self, input_values, output_hidden_states=False, return_dict=True):
        del return_dict
        batch, samples = input_values.shape
        time = max(1, samples // 2)
        states = tuple(
            torch.full((batch, time, 4), float(index), device=input_values.device)
            for index in range(4)
        )
        return SimpleNamespace(
            last_hidden_state=states[-1],
            hidden_states=states if output_hidden_states else None,
        )


def test_huggingface_wavlm_stays_frozen_but_layer_mix_gets_gradient(monkeypatch):
    fake = _FakeHFWavLM()
    monkeypatch.setattr(condition_encoder, "_load_huggingface_wavlm", lambda _path: fake)
    encoder = WavLMSemanticEncoder(
        hidden_size=8,
        wavlm_path="fake-hf",
        d_model=6,
        layer_weighting=True,
    )
    output = encoder(torch.randn(2, 16), sample_rate=16000, target_len=5)
    output.square().mean().backward()
    assert encoder.layer_mix is not None
    assert encoder.layer_mix.logits.grad is not None
    assert encoder.projector[1].weight.grad is not None
    assert all(param.grad is None and not param.requires_grad for param in fake.parameters())


class _FakeMSWavLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(1.0))

    def extract_features(self, audio, **kwargs):
        batch, samples = audio.shape
        time = max(1, samples // 2)
        layers = []
        for index in range(4):  # pre-transformer + three transformer layers
            state = torch.full((time, batch, 4), float(index), device=audio.device)
            layers.append((state, None))
        final = layers[-1][0].transpose(0, 1)
        if kwargs.get("ret_layer_results"):
            return (final, layers), None
        return final, None


def test_microsoft_wavlm_layer_results_are_mixed(monkeypatch):
    fake = _FakeMSWavLM()
    cfg = SimpleNamespace(encoder_embed_dim=4, encoder_layers=3, normalize=False)
    monkeypatch.setattr(condition_encoder, "_is_microsoft_wavlm_pt", lambda _path: True)
    monkeypatch.setattr(condition_encoder, "_load_microsoft_wavlm_pt", lambda _path: (fake, cfg))
    encoder = WavLMSemanticEncoder(
        hidden_size=8,
        wavlm_path="fake.pt",
        d_model=6,
        layer_weighting=True,
    )
    features = encoder._extract_features(torch.randn(2, 16))
    assert isinstance(features, list)
    assert len(features) == 3
    mixed = encoder.layer_mix(features)
    torch.testing.assert_close(mixed, torch.full_like(mixed, 2.0))
