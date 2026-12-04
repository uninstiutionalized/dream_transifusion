"""Check padding, checkpoint identity and gradients through the original DiT."""
import copy

import pytest
import torch

from enhance_cfm.melo_phonemes import load_vocabulary
from enhance_cfm.phoneme_condition import MeloPhonemeEmbedding, collate_phoneme_records


def record(length):
    vocabulary = load_vocabulary()
    # Phone 0 is a real Melo boundary, not an automatic padding position.
    return dict(frontend=vocabulary['version'], vocabulary_sha256=vocabulary['sha256'],
                source_sha256='test', phoneme_length=length,
                phone_ids=[0]+[19]*(length-1), tone_ids=[1]*length, language_ids=[0]*length)


def test_padding_uses_lengths_and_does_not_erase_real_boundary():
    torch.manual_seed(23)
    module = MeloPhonemeEmbedding()
    batch = collate_phoneme_records([record(4), record(2)], mel_lengths=[8, 8])
    hidden, mask = module(**batch, seq_len=8)
    assert hidden.shape == (2, 8, 512)
    assert mask.sum(1).tolist() == [4, 2]
    assert hidden[0, 0].abs().sum() > 0
    assert hidden[~mask].count_nonzero() == 0
    with pytest.raises(ValueError, match='truncat'):
        module(**batch, seq_len=3)
    with pytest.raises(ValueError, match='truncate'):
        collate_phoneme_records([record(4)], mel_lengths=[3])


def test_checkpoint_rejects_different_vocabulary():
    module = MeloPhonemeEmbedding()
    state = copy.deepcopy(module.state_dict())
    state['_extra_state']['vocabulary_sha256'] = 'different'
    with pytest.raises(ValueError, match='protocol mismatch'):
        module.load_state_dict(state)


def test_original_dit_text_blocks_receive_gradients():
    from enhance_dream.sense_flow_decoder import _bootstrap_sense_inference_modules
    _bootstrap_sense_inference_modules()
    from sense.model.backbones.dit import DiT

    torch.set_num_threads(1)
    torch.manual_seed(24)
    embedding = MeloPhonemeEmbedding()
    dit = DiT(dim=64, depth=2, heads=2, dim_head=32, ff_mult=2,
              mel_dim=100, text_num_embeds=1, text_dim=512,
              conv_layers=2, text_mask_padding=True)
    batch = collate_phoneme_records([record(4), record(2)])
    state = torch.randn(2, 8, 100)
    noisy = torch.randn_like(state)
    target = torch.randn_like(state)
    optimizer = torch.optim.SGD(list(embedding.parameters()) + list(dit.parameters()),
                                lr=.01, foreach=False, fused=False)
    # SenSE's zero-initialized output projection blocks upstream gradients on
    # the very first update. A real nonzero flow target opens it on update 1.
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        hidden, mask = embedding(**batch, seq_len=8)
        output = dit.forward_with_text_embedding(
            state, torch.zeros_like(state), noisy, hidden, torch.rand(2), text_mask=mask)
        assert output.shape == state.shape and torch.isfinite(output).all()
        (output-target).square().mean().backward()
        if step == 0:
            optimizer.step()
    for table in (embedding.phone, embedding.tone, embedding.language):
        assert table.weight.grad is not None and table.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in dit.text_embed.text_blocks.parameters())
