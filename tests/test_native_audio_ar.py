import torch

from enhance_ar.model import IGNORE_ID, NativeAudioAR
from train import load_trainable_state, trainable_state_dict


def make_model(**overrides):
    kwargs = dict(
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
    kwargs.update(overrides)
    return NativeAudioAR(**kwargs)


def test_forward_backward_and_ntp_vocabulary():
    model = make_model()
    clean = torch.randint(0, 16, (2, 8))
    loss, metrics = model(torch.randn(2, 800), clean, 8000)
    loss.backward()
    assert torch.isfinite(loss)
    # 8 codes + EOS per row, both samples full length.
    assert metrics["ntp_tokens"] == 18
    assert len(metrics["per_sample_loss"]) == 2
    assert model.vocab_size == 19
    assert model.eos_token_id == 18


def test_variable_length_eos_and_padding_labels():
    model = make_model()
    condition = torch.zeros(2, 4, model.hidden_size)
    condition_mask = torch.tensor(
        [[True, True, True, False], [True, True, True, True]],
        dtype=torch.bool,
    )
    target = torch.tensor(
        [
            [0, 1, 2, model.eos_token_id, 0],
            [5, 6, 7, 8, 9],
        ]
    )
    # Second row still needs EOS as last valid token.
    target[1, 4] = model.eos_token_id
    packed = model.pack_sequence(
        condition,
        target,
        condition_mask=condition_mask,
        target_lengths=torch.tensor([4, 5]),
    )
    assert packed.target_offset == 6  # BOS + 4 cond + COND_END
    labels = packed.labels[0, packed.target_offset :]
    assert labels.tolist() == [0, 1, 2, model.eos_token_id, IGNORE_ID]
    assert packed.attention_mask[0, packed.target_offset :].tolist() == [
        True, True, True, True, False,
    ]
    assert packed.labels[0, : packed.target_offset].eq(IGNORE_ID).all()
    assert packed.attention_mask[0, 1:5].tolist() == [True, True, True, False]


def test_pack_training_batch_appends_eos_per_code_length():
    model = make_model()
    packed = model.pack_training_batch(
        source_audio=torch.zeros(2, 800),
        clean_codes=torch.arange(10).view(2, 5),
        source_sample_rate=8000,
        code_lengths=torch.tensor([3, 5]),
        valid_lengths=torch.tensor([480, 800]),
    )
    row0 = packed.labels[0, packed.target_offset :]
    valid = row0[row0 != IGNORE_ID]
    assert valid.tolist() == [0, 1, 2, model.eos_token_id]


def test_future_tokens_do_not_change_earlier_logits():
    torch.manual_seed(0)
    model = make_model().eval()
    condition = torch.randn(1, 4, model.hidden_size)
    target_a = torch.tensor([[1, 2, 3, model.eos_token_id]])
    target_b = torch.tensor([[1, 2, 7, model.eos_token_id]])
    packed_a = model.pack_sequence(condition, target_a)
    packed_b = model.pack_sequence(condition, target_b)
    logits_a = model(
        inputs_embeds=packed_a.inputs_embeds,
        attention_mask=packed_a.attention_mask,
        position_ids=packed_a.position_ids,
    )
    logits_b = model(
        inputs_embeds=packed_b.inputs_embeds,
        attention_mask=packed_b.attention_mask,
        position_ids=packed_b.position_ids,
    )
    # Positions through the second target token (index target_offset+1) must match.
    cutoff = packed_a.target_offset + 2
    torch.testing.assert_close(logits_a[:, :cutoff], logits_b[:, :cutoff], rtol=0, atol=0)
    assert not torch.equal(logits_a[:, cutoff], logits_b[:, cutoff])


def test_ntp_loss_covers_all_target_tokens_including_eos():
    model = make_model()
    packed = model.pack_training_batch(
        source_audio=torch.zeros(1, 800),
        clean_codes=torch.arange(6).view(1, 6),
        source_sample_rate=8000,
    )
    # After HF shift, every target id (6 codes + EOS) is a supervised label.
    shift_labels = packed.labels[:, 1:]
    assert int((shift_labels != IGNORE_ID).sum()) == 7
    assert packed.labels[0, packed.target_offset + 6] == model.eos_token_id


def test_stage1_yaml_loads_with_ar_parser():
    from enhance_ar.config import build_parser
    import train as dream_train

    defaults = dream_train._load_config_defaults(
        "configs/ar/train_native_audio_ar_162m_stage1.yaml",
        build_parser(),
    )
    assert defaults["ar_hidden_size"] == 768
    assert defaults["ar_num_layers"] == 19
    assert defaults["no_text_prompt"] is True
    assert defaults["audio_backend"] == "s3_sense"


def test_trainable_checkpoint_roundtrip():
    torch.manual_seed(3)
    model = make_model().eval()
    source = torch.randn(1, 800)
    clean = torch.randint(0, 16, (1, 6))
    before, _ = model(source, clean, 8000)
    state = trainable_state_dict(model)
    restored = make_model().eval()
    load_trainable_state(restored, state)
    after, _ = restored(source, clean, 8000)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
