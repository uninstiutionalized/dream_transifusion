import inspect
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from enhance_dream.dream_audio_adapter import (
    CUSTOM_SPECIAL_TOKENS,
    DreamAudioEnhancer,
    MASK_TOKEN,
)


class _FakeTokenizer:
    def __init__(self):
        self.text_ids = {
            "": [],
            "transcribe": [1],
            "one": [2],
            "two": [3],
            "three": [4],
            "added": [12],
        }
        self.special_ids = {
            token: 12 + index for index, token in enumerate(CUSTOM_SPECIAL_TOKENS)
        }

    def __len__(self):
        return 12

    def encode(self, text, add_special_tokens=False):
        if text in self.special_ids:
            return [self.special_ids[text]]
        return [token for word in text.split() for token in self.text_ids[word]]

    def __call__(self, texts, add_special_tokens=False, padding=True, return_tensors="pt"):
        rows = [self.encode(text, add_special_tokens=add_special_tokens) for text in texts]
        width = max(len(row) for row in rows)
        input_ids = torch.zeros(len(rows), width, dtype=torch.long)
        attention_mask = torch.zeros(len(rows), width, dtype=torch.long)
        for index, row in enumerate(rows):
            input_ids[index, : len(row)] = torch.tensor(row)
            attention_mask[index, : len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class _FakeDream(nn.Module):
    def __init__(self, vocab_size=29, hidden_size=8):
        super().__init__()
        self.input_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.backbone = nn.Linear(hidden_size, hidden_size, bias=False)
        self.output_embeddings = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.input_embeddings

    def get_output_embeddings(self):
        return self.output_embeddings

    def forward(self, inputs_embeds, **kwargs):
        hidden = self.backbone(inputs_embeds)
        return SimpleNamespace(hidden_states=(hidden,))


class _FakeConditionEncoder(nn.Module):
    condition_rate_hz = 10.0

    def __init__(self, hidden_size=8):
        super().__init__()
        self.projection = nn.Linear(1, hidden_size, bias=False)
        self.last_target_lengths = []

    def forward(self, audio, sample_rate, target_len):
        self.last_target_lengths.append(target_len)
        mono = audio.mean(dim=1) if audio.dim() == 3 else audio
        pooled = mono.mean(dim=-1, keepdim=True).unsqueeze(1)
        return self.projection(pooled).expand(-1, target_len, -1)


def _make_adapter():
    adapter = DreamAudioEnhancer.__new__(DreamAudioEnhancer)
    nn.Module.__init__(adapter)
    adapter.tokenizer = _FakeTokenizer()
    adapter.model = _FakeDream()
    adapter.text_vocab_size = len(adapter.tokenizer)
    adapter.audio_codebook_size = 4
    adapter.condition_encoder = _FakeConditionEncoder()
    adapter.register_buffer("audio_token_ids", torch.tensor([25, 26, 27, 28]), persistent=False)
    adapter.register_buffer(
        "custom_token_ids",
        torch.tensor(
            [adapter.tokenizer.special_ids[token] for token in CUSTOM_SPECIAL_TOKENS]
        ),
        persistent=False,
    )
    adapter.mask_token_id = adapter.tokenizer.special_ids[MASK_TOKEN]
    adapter.audio_input_embeddings = nn.Embedding(4, 8)
    adapter.custom_input_embeddings = nn.Embedding(len(CUSTOM_SPECIAL_TOKENS), 8)
    adapter.audio_output_head = nn.Linear(8, 4, bias=False)
    adapter.model.output_embeddings.requires_grad_(False)
    return adapter


def test_pack_asr_full_mask_uses_audio_duration_and_text_vocabulary():
    model = _make_adapter()
    packed = model.pack_asr_training_batch(
        source_audio=torch.randn(2, 200),
        transcripts=["one two", "three"],
        source_sample_rate=100,
        prompts=["transcribe", "transcribe"],
        valid_lengths=torch.tensor([80, 160]),
    )

    assert packed.target_mask.sum().item() == 3
    assert packed.labels[packed.target_mask].tolist() == [2, 3, 4]
    assert packed.labels[packed.target_mask].max().item() < model.text_vocab_size
    assert model.condition_encoder.last_target_lengths == [8, 16]


def test_text_logits_are_limited_to_original_vocabulary():
    model = _make_adapter()
    logits = model.text_logits_from_hidden(torch.randn(2, 3, 8))
    assert logits.shape == (2, 3, model.text_vocab_size)


def test_forward_keeps_existing_se_positional_argument_order():
    parameters = list(inspect.signature(DreamAudioEnhancer.forward).parameters)
    assert parameters[:4] == ["self", "source_audio", "clean_codes", "source_sample_rate"]


def test_asr_forward_defaults_to_full_mask_and_backpropagates_per_sample_mean():
    model = _make_adapter()
    loss, metrics = model(
        task="asr",
        source_audio=torch.randn(2, 200),
        transcripts=["one two", "three"],
        source_sample_rate=100,
        prompts=["transcribe", "transcribe"],
        valid_lengths=torch.tensor([80, 160]),
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert metrics["task"] == "asr"
    assert metrics["masked_tokens"] == 3
    torch.testing.assert_close(loss.detach(), torch.tensor(metrics["per_sample_loss"]).mean())
    assert model.condition_encoder.projection.weight.grad is not None
    assert model.model.backbone.weight.grad is not None
    assert model.model.output_embeddings.weight.grad is None
    assert model.audio_input_embeddings.weight.grad is not None
    assert model.audio_input_embeddings.weight.grad.count_nonzero().item() == 0
    assert model.audio_output_head.weight.grad is not None
    assert model.audio_output_head.weight.grad.count_nonzero().item() == 0
    assert not hasattr(model, "asr_output_head")


def test_asr_rejects_tokens_added_after_pretrained_text_vocabulary():
    model = _make_adapter()
    with pytest.raises(ValueError, match="outside original text vocabulary"):
        model.pack_asr_training_batch(
            source_audio=torch.randn(1, 100),
            transcripts=["added"],
            source_sample_rate=100,
        )


def test_mixed_forward_combines_se_and_asr_inside_one_model_call():
    model = _make_adapter()
    se_batch = {
        "source_audio": torch.randn(1, 100),
        "clean_codes": torch.tensor([[0, 1, 2]]),
        "source_sample_rate": 100,
        "prompts": ["transcribe"],
        "mask_ratio": 1.0,
        "mask_pattern": "random",
        "valid_lengths": torch.tensor([100]),
        "code_lengths": torch.tensor([3]),
    }
    asr_batch = {
        "source_audio": torch.randn(1, 100),
        "transcripts": ["one two"],
        "source_sample_rate": 100,
        "prompts": ["transcribe"],
        "mask_ratio": 1.0,
        "valid_lengths": torch.tensor([100]),
    }
    loss, metrics = model(task="mixed", se_batch=se_batch, asr_batch=asr_batch)
    loss.backward()

    expected = (metrics["se_loss"] + metrics["asr_loss"]) / 2
    torch.testing.assert_close(loss.detach(), torch.tensor(expected))
    assert metrics["task"] == "mixed"
    assert metrics["asr_fraction"] == 0.5
    assert metrics["se_samples"] == 1
    assert metrics["asr_samples"] == 1
    assert model.model.backbone.weight.grad is not None
    assert model.condition_encoder.projection.weight.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_mixed_forward_backward_on_cuda():
    model = _make_adapter().cuda()
    loss, metrics = model(
        task="mixed",
        se_batch={
            "source_audio": torch.randn(1, 160, device="cuda"),
            "clean_codes": torch.tensor([[0, 1, 2, 3]], device="cuda"),
            "source_sample_rate": 100,
            "prompts": ["transcribe"],
            "mask_ratio": 1.0,
            "mask_pattern": "random",
            "valid_lengths": torch.tensor([160], device="cuda"),
            "code_lengths": torch.tensor([4], device="cuda"),
        },
        asr_batch={
            "source_audio": torch.randn(1, 150, device="cuda"),
            "transcripts": ["one two"],
            "source_sample_rate": 100,
            "prompts": ["transcribe"],
            "mask_ratio": 1.0,
            "valid_lengths": torch.tensor([150], device="cuda"),
        },
    )
    loss.backward()

    assert loss.is_cuda
    assert torch.isfinite(loss)
    assert metrics["task"] == "mixed"
    assert model.model.backbone.weight.grad is not None
    assert model.model.backbone.weight.grad.is_cuda
