from pathlib import Path

import torch
from torch import nn
from omegaconf import OmegaConf

from sense.model.llm_online_batch import LLMOnlineBatchProcessor


class FakeS3:
    def __init__(self):
        self.sample_rate = None

    def encode(self, waveform, valid_lengths, *, sample_rate):
        self.sample_rate = sample_rate
        codes = torch.tensor([[1, 2, 3], [4, 5, 0]], device=waveform.device)
        lengths = torch.tensor([3, 2], device=waveform.device)
        return codes, lengths


class FakeMel(nn.Module):
    def forward(self, waveform):
        frames = waveform.shape[-1] // 160
        return torch.zeros(waveform.shape[0], 80, frames, device=waveform.device)


def test_online_llm_batch_uses_16k_clean_s3_targets_and_appends_eos():
    s3 = FakeS3()
    processor = LLMOnlineBatchProcessor(
        "speech_tokenizer_v1",
        None,
        "cpu",
        sample_rate=16_000,
        token_eos=4098,
        mel_spec_module=FakeMel(),
        s3_encoder=s3,
    )
    batch = {
        "clean": torch.zeros(2, 1, 1600),
        "degraded": torch.zeros(2, 1, 1600),
        "valid_lengths": torch.tensor([1600, 1280]),
    }
    mel, mel_lens, targets, target_lens, noisy, wav_lens = processor(batch, None, "cpu")
    assert s3.sample_rate == 16_000
    assert mel.shape == (2, 10, 80)
    assert mel_lens.tolist() == [10, 8]
    assert target_lens.tolist() == [4, 3]
    assert targets.tolist() == [[1, 2, 3, 4098], [4, 5, 4098, -1]]
    assert noisy.shape == (2, 1600)
    assert torch.equal(wav_lens, batch["valid_lengths"])


def test_stage1_config_matches_dream_gsr_16k_data_contract():
    path = Path(__file__).parents[1] / "src/sense/configs/SenSE_LLM_Online_16k_Stage1.yaml"
    cfg = OmegaConf.load(path)
    assert cfg.data.sample_rate == 16_000
    assert cfg.data.data_config == "configs/data/en_zh_mls_612_v2.yaml"
    assert cfg.data.degradation_config == "configs/degradation/v2_stage1_balanced_16k.yaml"
    assert list(cfg.data.length_bucket_boundaries_sec) == [3.0, 4.5, 6.0, 7.5, 9.0, 10.0]
    assert cfg.optim.max_updates == 50_000
    assert cfg.model.arch.freeze_encoder is True
    assert cfg.ckpts.resume is False
