"""Melo-style phone + tone + language embeddings for the original SenSE DiT."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .melo_phonemes import DEFAULT_VOCAB, load_vocabulary, validate_record


def collate_phoneme_records(records, mel_lengths=None, vocab_path=DEFAULT_VOCAB):
    """CPU collation; padding is identified by lengths, never by phone ID 0."""
    vocabulary = load_vocabulary(vocab_path)
    if not records:
        raise ValueError('Empty phoneme batch')
    for record in records:
        validate_record(record, vocabulary)
    if len({r['source_sha256'] for r in records}) != 1:
        raise ValueError('Mixed G2P resource versions in batch')
    lengths = [r['phoneme_length'] for r in records]
    if mel_lengths is not None:
        if len(mel_lengths) != len(records) or any(p > m for p, m in zip(lengths, mel_lengths)):
            raise ValueError('Phoneme sequence exceeds Mel length; never silently truncate text')
    result = {'phoneme_lengths': torch.tensor(lengths, dtype=torch.long)}
    for field in ('phone_ids', 'tone_ids', 'language_ids'):
        values = torch.zeros(len(records), max(lengths), dtype=torch.long)
        for i, record in enumerate(records):
            values[i, :lengths[i]] = torch.tensor(record[field], dtype=torch.long)
        result[field] = values
    return result


class MeloPhonemeEmbedding(nn.Module):
    """Replace only the token lookup, retaining SenSE's text post-processing.

    Return [B,T,512] + valid-prefix mask. The training G2PTextEmbedding
    adapter retains the original text positional encoding and ConvNeXt
    blocks. The original DiT still handles flow/noisy-Mel input projection
    and timestep/AdaLN operations.
    """
    def __init__(self, text_dim=512, vocab_path=DEFAULT_VOCAB):
        super().__init__()
        self.vocabulary = load_vocabulary(vocab_path)
        self.text_dim = int(text_dim)
        self.phone = nn.Embedding(len(self.vocabulary['symbols']), self.text_dim)
        self.tone = nn.Embedding(self.vocabulary['num_tones'], self.text_dim)
        self.language = nn.Embedding(self.vocabulary['num_languages'], self.text_dim)
        for table in (self.phone, self.tone, self.language):
            nn.init.normal_(table.weight, 0., self.text_dim ** -.5)

    def get_extra_state(self):
        return dict(vocabulary_sha256=self.vocabulary['sha256'], text_dim=self.text_dim,
                    bert_features=False, add_blank=False)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError('Checkpoint phoneme vocabulary/embedding protocol mismatch')

    def forward(self, phone_ids, tone_ids, language_ids, phoneme_lengths, seq_len):
        if phone_ids.ndim != 2 or phone_ids.shape != tone_ids.shape or phone_ids.shape != language_ids.shape:
            raise ValueError('Phone/tone/language IDs must have identical [B,L] shape')
        if phoneme_lengths.shape != (phone_ids.shape[0],):
            raise ValueError('Phoneme lengths must have shape [B]')
        width = phone_ids.shape[1]
        if width > seq_len:
            raise ValueError('Phonemes exceed Mel width; truncation is forbidden')
        hidden = (self.phone(phone_ids) + self.tone(tone_ids) +
                  self.language(language_ids)) * math.sqrt(self.text_dim)
        mask = torch.arange(width, device=hidden.device)[None] < phoneme_lengths[:, None]
        hidden = hidden.masked_fill(~mask[..., None], 0.)
        hidden = F.pad(hidden, (0, 0, 0, seq_len-width))
        mask = F.pad(mask, (0, seq_len-width), value=False)
        return hidden, mask
