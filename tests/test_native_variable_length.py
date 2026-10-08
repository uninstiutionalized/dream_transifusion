import torch
from torch import nn

from enhance_dream.native_audio_dlm import NativeAudioDLM


class RecordingConditionEncoder(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.calls = []

    def forward(self, audio, sample_rate, target_len):
        self.calls.append((tuple(audio.shape), sample_rate, target_len))
        return torch.zeros(audio.shape[0], target_len, self.hidden_size)


def make_native_packer(hidden_size: int = 8, codebook_size: int = 16):
    model = NativeAudioDLM.__new__(NativeAudioDLM)
    nn.Module.__init__(model)
    model.audio_codebook_size = codebook_size
    model.mask_token_id = codebook_size
    model.bos_token_id = codebook_size + 1
    model.eos_token_id = codebook_size + 2
    model.cond_start_token_id = codebook_size + 3
    model.cond_end_token_id = codebook_size + 4
    model.vocab_size = codebook_size + 5
    model.hidden_size = hidden_size
    model.audio_input_embeddings = nn.Embedding(model.vocab_size, hidden_size)
    model.condition_encoder = RecordingConditionEncoder(hidden_size)
    return model


def test_native_pack_training_batch_respects_variable_lengths():
    model = make_native_packer()
    packed = model.pack_training_batch(
        source_audio=torch.zeros(2, 10),
        clean_codes=torch.arange(10).view(2, 5),
        source_sample_rate=16000,
        mask_ratio=1.0,
        mask_pattern="random",
        code_lengths=torch.tensor([3, 5]),
        valid_lengths=torch.tensor([6, 10]),
    )

    assert model.condition_encoder.calls == [
        ((1, 6), 16000, 3),
        ((1, 10), 16000, 5),
    ]
    assert packed.target_mask.sum(dim=1).tolist() == [3, 5]

    condition_offset = 2
    target_offset = packed.target_offset
    assert packed.attention_mask[0, condition_offset:condition_offset + 5].tolist() == [
        True, True, True, False, False,
    ]
    assert packed.attention_mask[0, target_offset:target_offset + 5].tolist() == [
        True, True, True, False, False,
    ]
    assert packed.labels[0, target_offset:target_offset + 5].tolist() == [0, 1, 2, -100, -100]
