import json
from pathlib import Path

import soundfile as sf
import torch

from enhance_dream.audio_backend import WavTokenizerTargetAdapter, wav_lengths_to_code_lengths
from enhance_dream.diffusion_mask import _sample_device_mask, sample_token_mask
from online_degrade_pairs.audio_degrader import AudioDegrader
from online_degrade_pairs.audio_file_dataset import pad_crop
from online_degrade_pairs.pair_collator import create_pair_dataloader


def _write_wav(path: Path, seconds: float, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = torch.arange(int(sr * seconds), dtype=torch.float32) / sr
    y = (0.2 * torch.sin(2 * torch.pi * 440 * t)).numpy()
    sf.write(str(path), y, sr)


def test_pad_crop_variable_length_keeps_short_audio():
    audio = torch.randn(1, 8000)
    chunk, meta = pad_crop(audio, sample_size=16000, sample_rate=16000, variable_length=True)
    assert chunk.shape[-1] == 8000
    assert meta["valid_length"] == 8000
    assert meta["truncated"] is False


def test_pad_crop_variable_length_truncates_long_audio():
    audio = torch.randn(1, 48000)
    chunk, meta = pad_crop(
        audio,
        sample_size=16000,
        sample_rate=16000,
        random_crop=False,
        variable_length=True,
    )
    assert chunk.shape[-1] == 16000
    assert meta["valid_length"] == 16000
    assert meta["truncated"] is True


def test_wav_lengths_to_code_lengths_matches_wavtokenizer_hop():
    lengths = torch.tensor([24000, 319, 320, 321, 71999])
    code_lengths = wav_lengths_to_code_lengths(lengths, sample_rate=24000, token_rate=75.0)
    assert code_lengths.tolist() == [75, 1, 1, 2, 225]


def test_sample_token_mask_respects_per_sample_lengths():
    mask = sample_token_mask(
        batch_size=2,
        length=10,
        mask_ratio=1.0,
        pattern="random",
        lengths=torch.tensor([4, 7]),
    )
    assert mask.shape == (2, 10)
    assert int(mask[0].sum()) == 4
    assert int(mask[1].sum()) == 7
    assert not mask[0, 4:].any()
    assert not mask[1, 7:].any()


def test_device_mask_preserves_counts_and_padding():
    lengths = torch.tensor([4, 7, 10])
    for pattern in ("random", "span", "mixed"):
        mask = _sample_device_mask(lengths, 10, 1.0, pattern, 5, 50)
        assert mask.sum(dim=1).tolist() == [4, 7, 10]
        assert not mask[0, 4:].any()
        assert not mask[1, 7:].any()


def test_variable_length_dataloader_pads_and_reports_lengths(tmp_path: Path):
    root = tmp_path / "clean"
    _write_wav(root / "short.wav", seconds=0.5)
    _write_wav(root / "long.wav", seconds=2.0)
    manifest = tmp_path / "clean.json"
    manifest.write_text(
        json.dumps(
            {
                "name": "clean_a",
                "root": str(root),
                "num_files": 2,
                "files": ["short.wav", "long.wav"],
            }
        ),
        encoding="utf-8",
    )
    degrader = AudioDegrader(
        sample_rate=16000,
        noise_prob=0.0,
        reverb_prob=0.0,
        clip_prob=0.0,
        lowpass_prob=0.0,
        downsample_prob=0.0,
        dynamic_eq_prob=0.0,
        normalize_output=False,
    )
    loader = create_pair_dataloader(
        clean_sources=[
            {"name": "clean_a", "type": "filelist", "filelist": str(manifest), "weight": 1.0},
        ],
        samples_per_epoch=4,
        sample_rate=16000,
        sample_size=16000,
        batch_size=2,
        degrader=degrader,
        variable_length=True,
        shuffle=False,
        num_workers=0,
        drop_last=True,
        prompt_library=None,
    )
    batch = next(iter(loader))
    assert batch["clean"].shape[0] == 2
    assert batch["clean"].shape[-1] == int(batch["valid_lengths"].max())
    assert batch["valid_lengths"].dtype == torch.long
    assert int(batch["valid_lengths"].min()) <= int(batch["valid_lengths"].max())
    assert int(batch["valid_lengths"].max()) <= 16000


class _FakeCodec:
    sample_rate = 24000
    device = torch.device("cpu")

    def encode_wav(self, wav):
        # pretend hop=320
        return torch.zeros(wav.shape[0], wav.shape[-1] // 320, dtype=torch.long)


def test_wavtokenizer_adapter_encode_wav_with_lengths():
    adapter = WavTokenizerTargetAdapter(_FakeCodec(), token_rate=75.0)
    wav = torch.zeros(2, 24000)
    codes, code_lengths = adapter.encode_wav_with_lengths(
        wav,
        valid_lengths=torch.tensor([8000, 24000]),
    )
    assert codes.shape == (2, 75)
    assert code_lengths.tolist() == [25, 75]
