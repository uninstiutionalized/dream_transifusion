"""G2P condition in the original SenSE CFM: only replace its text lookup.

Packed text is [B,L,3] (phone, tone, language); -1 marks batch padding.
G2P itself is cached on CPU. All trainable embeddings stay inside the DiT.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .melo_phonemes import DEFAULT_VOCAB, load_vocabulary
from .phoneme_condition import MeloPhonemeEmbedding, collate_phoneme_records


def pack_records(records, mel_lengths=None, vocab_path=DEFAULT_VOCAB):
    batch = collate_phoneme_records(records, mel_lengths, vocab_path)
    text = torch.stack([batch[key] for key in ('phone_ids', 'tone_ids', 'language_ids')], -1)
    mask = torch.arange(text.shape[1])[None] < batch['phoneme_lengths'][:, None]
    return text.masked_fill(~mask[..., None], -1)


class G2PTextEmbedding(nn.Module):
    """Retain the original text position/ConvNeXt modules and learned CFG null."""
    def __init__(self, original, vocab_path=DEFAULT_VOCAB):
        super().__init__()
        if not original.mask_padding or original.text_alignment != 'prefix_pad':
            raise ValueError('G2P requires text_mask_padding=true and prefix_pad')
        dim = original.text_embed.embedding_dim
        self.phonemes = MeloPhonemeEmbedding(dim, vocab_path)
        # The original SenSE filler embedding is the CFG null condition.
        self.null = nn.Parameter(original.text_embed.weight[0].detach().clone())
        self.extra_modeling = original.extra_modeling
        if self.extra_modeling:
            self.register_buffer('freqs_cis', original.freqs_cis, persistent=False)
            self.text_blocks = original.text_blocks

    def forward(self, text, seq_len, drop_text=False):
        if text.ndim != 3 or text.shape[-1] != 3:
            raise ValueError('G2P requires packed [B,L,3] phone/tone/language IDs')
        lengths = (text[..., 0] >= 0).sum(1)
        safe = text.clamp_min(0)
        hidden, mask = self.phonemes(safe[..., 0], safe[..., 1], safe[..., 2], lengths, seq_len)
        if drop_text:
            hidden = self.null[None, None].expand_as(hidden)
        if self.extra_modeling:
            if seq_len > self.freqs_cis.shape[0]:
                raise ValueError('G2P sequence exceeds the original positional table')
            hidden = hidden + self.freqs_cis[:seq_len][None]
            hidden = hidden.masked_fill(~mask[..., None], 0.)
            for block in self.text_blocks:
                hidden = block(hidden)
                hidden = hidden.masked_fill(~mask[..., None], 0.)
        return hidden.masked_fill(~mask[..., None], 0.)


def build_g2p_cfm(config, *, cfm_class=None, dit_class=None):
    if cfm_class is None:
        from enhance_dream.sense_flow_decoder import _bootstrap_sense_inference_modules
        _bootstrap_sense_inference_modules()
        from sense.model.cfm import CFM
        from sense.model.backbones.dit import DiT
        cfm_class, dit_class = CFM, DiT
    opts = dict(config['model'])
    opts.pop('text_num_embeds', None)
    vocab_path = config['semantic_tokenizer']['vocabulary']
    transformer = dit_class(**opts, text_num_embeds=1, mel_dim=100)
    transformer.text_embed = G2PTextEmbedding(transformer.text_embed, vocab_path)
    return cfm_class(transformer,
        mel_spec_kwargs=dict(target_sample_rate=24000, n_mel_channels=100, hop_length=256,
                             win_length=1024, n_fft=1024, mel_spec_type='bigvgan'),
        **config['cfm'])


class G2PFrontend:
    tokenizer_name = 'g2p'
    semantic_source = 'clean_transcript'
    token_rate = None  # Phonemes have no fixed acoustic frame rate.
    waveform_convention = 'peak_normalized_clean_then_existing_degradation'
    waveform_scale = 1.0

    def __init__(self, device, vocab_path=DEFAULT_VOCAB, dsp_device='cpu'):
        self.device = torch.device(device)
        self.dsp_device = torch.device(dsp_device or device)
        self.vocab_path = Path(vocab_path)
        self.codebook_size = len(load_vocabulary(vocab_path)['symbols'])

    @torch.no_grad()
    def __call__(self, pairs):
        from sense.model.paper_frontend import _bigvgan_mel_batch
        clean = _bigvgan_mel_batch([p['clean'].to(self.dsp_device) for p in pairs])
        noisy = _bigvgan_mel_batch([p['degraded'].to(self.dsp_device) for p in pairs])
        lengths = [m.shape[0] for m in clean]
        if [m.shape[0] for m in noisy] != lengths:
            raise ValueError('G2P clean/noisy Mel lengths differ')
        text = pack_records([p['phonemes'] for p in pairs], lengths, self.vocab_path)
        result = dict(inp=pad_sequence(clean, batch_first=True).to(self.device),
                      noisy_inp=pad_sequence(noisy, batch_first=True).to(self.device),
                      text=text.to(self.device),
                      lens=torch.tensor(lengths, dtype=torch.long, device=self.device))
        if not torch.isfinite(result['inp']).all() or not torch.isfinite(result['noisy_inp']).all():
            raise ValueError('Nonfinite G2P Mel features')
        return result
