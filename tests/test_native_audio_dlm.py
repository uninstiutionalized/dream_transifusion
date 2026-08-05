import torch

from enhance_dream.native_audio_dlm import NativeAudioDLM
from train import load_trainable_state, trainable_state_dict


def make_model():
    return NativeAudioDLM(
        wavlm_path="unused", wavlm_sample_rate=16000, audio_codebook_size=64,
        condition_mode="mel", semantic_backbone="none", fusion_mode="sum",
        condition_time_mode="target", condition_rate_hz=50.0, fusion_hidden_size=64,
        fusion_num_layers=1, fusion_num_heads=4, fusion_ffn_size=128,
        condition_dropout=0.0, sample_rate=8000, mel_n_fft=128, mel_hop_length=64,
        mel_n_mels=16, torch_dtype=torch.float32, hidden_size=64, num_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
    )


def test_native_forward_backward_and_audio_only_vocabulary():
    model = make_model()
    clean = torch.randint(0, 64, (2, 10))
    loss, metrics = model(torch.randn(2, 800), clean, 8000, prompts=["ignored", "ignored"], mask_ratio=1.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert metrics["masked_tokens"] == 20
    assert len(metrics["per_sample_loss"]) == 2
    torch.testing.assert_close(
        loss.detach(),
        torch.tensor(metrics["per_sample_loss"]).mean(),
    )
    assert model.vocab_size == 69
    assert not hasattr(model, "tokenizer")


def test_generation_layout_and_checkpoint_roundtrip():
    torch.manual_seed(7)
    model = make_model().eval()
    source = torch.randn(1, 800)
    condition = model.encode_condition(source, 8000, 10)
    target = torch.full((1, 10), model.mask_token_id)
    args = model.generation_inputs(condition, target)
    before = model.forward_audio_logits(args[0], args[1], args[2])[0]
    state = trainable_state_dict(model)

    restored = make_model().eval()
    load_trainable_state(restored, state)
    condition2 = restored.encode_condition(source, 8000, 10)
    args2 = restored.generation_inputs(condition2, target)
    after = restored.forward_audio_logits(args2[0], args2[1], args2[2])[0]
    torch.testing.assert_close(before, after, rtol=0, atol=0)
