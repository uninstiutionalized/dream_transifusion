import torch

from enhance_ar.inference import (
    expected_token_cap,
    generated_code_lengths,
    restore_codes_ar,
)
from enhance_ar.model import NativeAudioAR
from enhance_dream.inference import _stitch_chunks_with_crossfade, _varlen_chunk_starts
from train import load_trainable_state, trainable_state_dict


def make_model():
    return NativeAudioAR(
        wavlm_path="unused",
        wavlm_sample_rate=16000,
        audio_codebook_size=16,
        condition_mode="mel",
        semantic_backbone="none",
        fusion_mode="sum",
        condition_time_mode="target",
        condition_rate_hz=50.0,
        fusion_hidden_size=32,
        fusion_num_layers=1,
        fusion_num_heads=4,
        fusion_ffn_size=64,
        condition_dropout=0.0,
        sample_rate=8000,
        mel_n_fft=128,
        mel_hop_length=64,
        mel_n_mels=16,
        torch_dtype=torch.float32,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
    )


def test_trim_generated_tokens_stops_at_eos_and_drops_specials():
    model = make_model()
    tokens = torch.tensor([1, model.bos_token_id, 2, model.eos_token_id, 3, -1])
    assert model.trim_generated_tokens(tokens).tolist() == [1, 2]
    assert model.trim_generated_tokens(torch.tensor([1, 2, 3]), max_tokens=2).tolist() == [1, 2]


def test_generate_codes_respects_eos_and_length_cap():
    torch.manual_seed(0)
    model = make_model().eval()
    condition = torch.randn(1, 3, model.hidden_size)
    codes, lengths = restore_codes_ar(model, condition, max_new_tokens=4, max_audio_tokens=4)
    assert codes.shape[0] == 1
    assert codes.shape[1] <= 4
    assert int(lengths[0]) <= 4
    assert (codes < model.audio_codebook_size).all()


def test_generate_codes_hits_explicit_length_cap_without_eos():
    model = make_model().eval()

    def never_eos(inputs_embeds, attention_mask, position_ids, past_key_values=None, use_cache=False):
        del attention_mask, position_ids, past_key_values, use_cache
        batch, length = inputs_embeds.shape[:2]
        logits = torch.zeros(batch, length, model.vocab_size, device=inputs_embeds.device)
        logits[..., 3] = 10.0
        return logits, None

    model.forward_audio_logits = never_eos  # type: ignore[method-assign]
    codes, lengths = restore_codes_ar(model, torch.randn(1, 2, model.hidden_size), max_new_tokens=5)
    assert codes.shape == (1, 5)
    assert codes.tolist() == [[3, 3, 3, 3, 3]]
    assert lengths.tolist() == [5]


def test_generated_code_lengths_keep_interior_zeros():
    codes = torch.tensor([[1, 0, 2, 0, 0], [4, 5, 0, 0, 0]])
    assert generated_code_lengths(codes).tolist() == [3, 2]


def test_expected_token_cap_grows_with_duration():
    short = expected_token_cap(16000, sample_rate=16000, token_rate=50.0, slack=1.2)
    long = expected_token_cap(160000, sample_rate=16000, token_rate=50.0, slack=1.2)
    assert short < long
    assert short >= 8


def test_chunk_crossfade_preserves_total_length():
    starts = _varlen_chunk_starts(1010, 1000, 900)
    assert starts == [0, 900]
    first = torch.ones(1000)
    second = torch.full((110,), 3.0)
    output = _stitch_chunks_with_crossfade([first, second], [0, 900], 1010)
    assert output.shape == (1010,)


def test_generation_checkpoint_roundtrip():
    torch.manual_seed(11)
    model = make_model().eval()
    condition = torch.randn(1, 3, model.hidden_size)
    before_codes, before_lengths = restore_codes_ar(model, condition, max_new_tokens=6)
    restored = make_model().eval()
    load_trainable_state(restored, trainable_state_dict(model))
    after_codes, after_lengths = restore_codes_ar(restored, condition, max_new_tokens=6)
    torch.testing.assert_close(before_codes.float(), after_codes.float(), rtol=0, atol=0)
    torch.testing.assert_close(before_lengths.float(), after_lengths.float(), rtol=0, atol=0)
