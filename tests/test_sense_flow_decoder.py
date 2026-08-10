from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
import pytest

from enhance_dream.sense_flow_decoder import SenseFlowDecoder


class _FakeMelSpec(torch.nn.Module):
    def __init__(self, n_mel: int = 100, hop: int = 256):
        super().__init__()
        self.n_mel = n_mel
        self.hop = hop

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # [B, T] → [B, n_mel, frames]
        frames = max(1, wav.shape[-1] // self.hop)
        return torch.zeros(wav.shape[0], self.n_mel, frames, device=wav.device)


class _FakeCFM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.last_kwargs = None
        self.register_buffer("dummy", torch.tensor(0.0))

    def sample(self, **kwargs):
        self.last_kwargs = kwargs
        b, n, d = kwargs["cond"].shape
        generated = torch.zeros(b, n, d, device=kwargs["cond"].device)
        return generated, None


class _FakeVocoder(torch.nn.Module):
    def __init__(self, hop: int = 256):
        super().__init__()
        self.hop = hop

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel [B, n_mel, frames] → [B, frames * hop]
        return torch.zeros(mel.shape[0], mel.shape[-1] * self.hop)


def _mel_cfg(hop: int = 256, sr: int = 24000):
    return SimpleNamespace(
        n_fft=1024,
        hop_length=hop,
        win_length=1024,
        n_mel_channels=100,
        target_sample_rate=sr,
        mel_spec_type="bigvgan",
    )


def _make_decoder(**kwargs) -> SenseFlowDecoder:
    hop = 256
    defaults = dict(
        fm_model=_FakeCFM(),
        vocoder=_FakeVocoder(hop=hop),
        mel_spec=_FakeMelSpec(hop=hop),
        mel_spec_cfg=_mel_cfg(hop=hop),
        device="cpu",
        sample_rate=24000,
        match_rms=False,
        seed=0,
    )
    defaults.update(kwargs)
    return SenseFlowDecoder(**defaults)


def test_decode_requires_condition_wav():
    decoder = _make_decoder()
    with pytest.raises(ValueError, match="condition_wav"):
        decoder.decode_to_wav(torch.zeros(1, 10, dtype=torch.long))


def test_decode_oracle_no_ref_kwargs():
    decoder = _make_decoder()
    codes = torch.arange(20, dtype=torch.long).unsqueeze(0)
    noisy = torch.randn(1, 24000)
    wave = decoder.decode_to_wav(codes, condition_wav=noisy)

    assert wave.ndim == 2
    assert wave.shape[0] == 1
    assert wave.shape[1] > 0

    kw = decoder.fm_model.last_kwargs
    assert kw["no_ref_audio"] is True
    assert kw["no_noisy_audio"] is False
    assert kw["no_token"] is False
    assert kw["steps"] == 8
    assert kw["cfg_strength"] == 0.5
    assert kw["sway_sampling_coef"] == -1.0
    assert kw["seed"] == 0
    assert torch.equal(kw["text"], codes)
    assert kw["cond"].shape == kw["cond_noisy"].shape
    assert int(kw["lens"][0]) == 0
    assert int(kw["duration"][0]) == kw["cond"].shape[1]


def test_decode_batch_and_rms_match():
    decoder = _make_decoder(match_rms=True)
    codes = torch.zeros(2, 15, dtype=torch.long)
    noisy = torch.ones(2, 24000) * 0.5
    wave = decoder.decode_to_wav(codes, condition_wav=noisy)
    assert wave.shape[0] == 2
    # Fake vocoder returns zeros → after RMS match still finite.
    assert torch.isfinite(wave).all()


def test_decode_rejects_sample_rate_mismatch():
    with pytest.raises(ValueError, match="sample_rate"):
        SenseFlowDecoder(
            fm_model=_FakeCFM(),
            vocoder=_FakeVocoder(),
            mel_spec=_FakeMelSpec(),
            mel_spec_cfg=_mel_cfg(sr=24000),
            device="cpu",
            sample_rate=16000,
        )


def test_build_sense_flow_decoder_helper(monkeypatch):
    from enhance_dream.audio_backend import build_sense_flow_decoder

    captured = {}

    class _FakeDecoder:
        backend_name = "s3_sense"

        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.sample_rate = kwargs.get("sample_rate", 24000)
            self.device = torch.device("cpu")

        def decode_to_wav(self, codes, *, condition_wav=None, condition_sample_rate=None):
            del condition_sample_rate
            assert condition_wav is not None
            return torch.zeros(codes.shape[0], 8)

    monkeypatch.setattr(
        "enhance_dream.sense_flow_decoder.SenseFlowDecoder",
        _FakeDecoder,
    )
    args = SimpleNamespace(
        device="cpu",
        sense_root="/tmp/sense",
        sense_fm_config="/tmp/cfg.yaml",
        sense_fm_ckpt="/tmp/ckpt.safetensors",
        sense_vocoder_path="/tmp/bigvgan",
        sample_rate=24000,
        sense_nfe_step=4,
        sense_cfg_strength=0.25,
        sense_sway_sampling_coef=-0.5,
        sense_seed=7,
        sense_match_rms=False,
    )
    decoder = build_sense_flow_decoder(args)
    assert isinstance(decoder, _FakeDecoder)
    assert captured["nfe_step"] == 4
    assert captured["cfg_strength"] == 0.25
    assert captured["seed"] == 7
    assert captured["match_rms"] is False


def test_build_audio_backend_s3_sense(monkeypatch):
    from enhance_dream.audio_backend import build_audio_backend

    class _Tok:
        backend_name = "s3_sense"
        codebook_size = 4096
        token_rate = 50.0
        sample_rate = 24000
        device = torch.device("cpu")

        def encode_wav(self, wav):
            return torch.zeros(wav.shape[0], 4, dtype=torch.long)

    class _Dec:
        backend_name = "s3_sense"
        sample_rate = 24000
        device = torch.device("cpu")

        def decode_to_wav(self, codes, *, condition_wav=None, condition_sample_rate=None):
            del condition_sample_rate
            assert condition_wav is not None
            return torch.zeros(codes.shape[0], 16)

    monkeypatch.setattr(
        "enhance_dream.audio_backend.build_s3_tokenizer_target",
        lambda args: _Tok(),
    )
    monkeypatch.setattr(
        "enhance_dream.audio_backend.build_sense_flow_decoder",
        lambda args: _Dec(),
    )
    args = SimpleNamespace(audio_backend="s3_sense", device="cpu")
    backend = build_audio_backend(args)
    assert backend.name == "s3_sense"
    assert backend.legacy_codec is backend.tokenizer
    meta = backend.metadata()
    assert meta["tokenizer_type"] == "s3_sense"
    assert meta["decoder_type"] == "s3_sense"
    assert meta["token_rate"] == 50.0


def test_s3_sense_train_skips_decoder(monkeypatch):
    from enhance_dream.audio_backend import UnloadedWaveformDecoder, build_s3_sense_backend

    class _Tok:
        backend_name = "s3_sense"
        sample_rate = 24000
        codebook_size = 4096
        token_rate = 50.0
        device = torch.device("cpu")

        def encode_wav(self, wav):
            return torch.zeros(wav.shape[0], 4, dtype=torch.long)

    monkeypatch.setattr(
        "enhance_dream.audio_backend.build_s3_tokenizer_target",
        lambda args: _Tok(),
    )

    def _should_not_load(args):
        raise AssertionError("decoder should not load when sense_load_decoder=False")

    monkeypatch.setattr(
        "enhance_dream.audio_backend.build_sense_flow_decoder",
        _should_not_load,
    )
    args = SimpleNamespace(
        audio_backend="s3_sense",
        sense_load_decoder=False,
        audio_codebook_size=4096,
        audio_token_rate=50.0,
        device="cpu",
    )
    backend = build_s3_sense_backend(args)
    assert isinstance(backend.decoder, UnloadedWaveformDecoder)
    with pytest.raises(RuntimeError, match="was not loaded"):
        backend.decoder.decode_to_wav(torch.zeros(1, 4, dtype=torch.long))


def test_assert_compatible_audio_backend():
    from enhance_dream.audio_backend import assert_compatible_audio_backend

    wav = {"audio_backend": "wavtokenizer", "token_rate": 75.0, "codebook_size": 4096, "tokenizer_type": "wavtokenizer"}
    s3 = {"audio_backend": "s3_sense", "token_rate": 50.0, "codebook_size": 4096, "tokenizer_type": "s3_sense"}
    assert_compatible_audio_backend(wav, wav)
    # legacy checkpoint without audio_backend key is treated as wavtokenizer
    assert_compatible_audio_backend({"audio_codebook_size": 4096}, wav)
    with pytest.raises(ValueError, match="Incompatible audio backend"):
        assert_compatible_audio_backend(wav, s3)


@pytest.mark.skipif(
    not Path(
        "/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/ckpts/SenSE_Base/SenSE_CFM.safetensors"
    ).is_file(),
    reason="SenSE CFM checkpoint not available",
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    __import__("os").environ.get("RUN_SENSE_SMOKE", "") != "1",
    reason="set RUN_SENSE_SMOKE=1 to run real CFM+BigVGAN smoke",
)
def test_sense_flow_decoder_real_cuda_smoke():
    from enhance_dream.sense_flow_decoder import SenseFlowDecoder

    decoder = SenseFlowDecoder(device="cuda", nfe_step=2, match_rms=True)
    codes = torch.randint(0, 4096, (1, 50))
    noisy = torch.randn(1, 24000) * 0.05
    wav = decoder.decode_to_wav(codes, condition_wav=noisy)
    assert wav.ndim == 2
    assert wav.shape[0] == 1
    assert wav.shape[1] > 1000
    assert torch.isfinite(wav).all()
