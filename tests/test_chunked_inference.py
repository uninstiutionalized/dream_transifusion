import torch
from torch import nn

from sense.infer.chunked_enhancement import (
    enhance_waveform_chunked,
    stitch_chunks_with_crossfade,
    trim_generated_tokens,
    variable_window_starts,
)


def test_variable_window_starts_keep_fixed_hop_for_short_tail():
    assert variable_window_starts(1000, 1000, 900) == [0]
    assert variable_window_starts(1010, 1000, 900) == [0, 900]
    assert variable_window_starts(2500, 1000, 900) == [0, 900, 1800]


def test_trim_generated_tokens_stops_at_eos_and_rejects_special_ids():
    tokens = torch.tensor([1, 4096, 2, 4098, 3, -1])
    assert trim_generated_tokens(tokens).tolist() == [1, 2]
    assert trim_generated_tokens(torch.tensor([1, 2, 3]), max_tokens=2).tolist() == [1, 2]


def test_linear_crossfade_preserves_total_length():
    first = torch.ones(10)
    second = torch.full((6,), 3.0)
    output = stitch_chunks_with_crossfade([first, second], [0, 8], 14)
    assert output.shape == (14,)
    assert output[:8].tolist() == [1.0] * 8
    assert output[-4:].tolist() == [3.0] * 4
    assert output[8] == 1.0
    assert output[9] == 3.0


class FakeLLMMel(nn.Module):
    def forward(self, waveform):
        frames = max(1, waveform.shape[-1] // 10)
        return torch.zeros(waveform.shape[0], 128, frames, device=waveform.device)


class FakeFMMel(nn.Module):
    def forward(self, waveform):
        frames = max(1, waveform.shape[-1] // 15)
        return torch.ones(waveform.shape[0], 1, frames, device=waveform.device)


class FakeLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.caps = []

    def generate(self, mels, mels_len, *, max_new_tokens, **kwargs):
        self.caps.append((mels.shape[1], int(mels_len[0]), max_new_tokens))
        return torch.tensor([[1, 2, 3, 4098]], device=mels.device)


class FakeFM(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.seeds = []

    def sample(self, *, cond_noisy, seed, **kwargs):
        self.seeds.append(seed)
        return cond_noisy, None


class FakeVocoder(nn.Module):
    def forward(self, mel):
        return mel[:, 0].repeat_interleave(15, dim=-1)


def test_chunked_sense_runs_complete_pipeline_per_window():
    llm = FakeLLM()
    fm = FakeFM()
    noisy = torch.ones(101)
    enhanced, info = enhance_waveform_chunked(
        noisy,
        100,
        llm_model=llm,
        fm_model=fm,
        vocoder=FakeVocoder(),
        llm_mel_spec=FakeLLMMel(),
        fm_mel_spec=FakeFMMel(),
        llm_sample_rate=100,
        fm_sample_rate=150,
        output_sample_rate=150,
        window_seconds=1.0,
        hop_seconds=0.9,
        token_rate=5.0,
        no_ref_audio=True,
        nfe_steps=1,
        seed=7,
        device="cpu",
    )
    assert enhanced.shape == (1, 152)
    assert info["num_windows"] == 2
    assert info["window_starts"] == [0, 90]
    assert info["token_counts"] == [3, 3]
    assert fm.seeds == [7, 8]
    assert len(llm.caps) == 2
    assert all(cap <= 14 for _, _, cap in llm.caps)
