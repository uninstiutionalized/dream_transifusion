"""Per-utterance BigVGAN and S3-v1 features, padded only after extraction."""

from __future__ import annotations

from functools import lru_cache

import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence

from sense.model.modules import get_bigvgan_mel_spectrogram


@lru_cache(maxsize=8)
def _s3_window(device):
    # Match upstream's CPU-created periodic window. CANN 8.2's direct
    # hann_window factory can dispatch an unsupported integer in-place cosine.
    return torch.hann_window(400, dtype=torch.float32).to(device)


def s3_log_mel_real(waveform):
    """S3's exact power/log normalization using real/imag STFT components.

    Avoid complex abs (unsupported on CANN 8.2); no model is moved to CPU.
    The filterbank is supplied by the installed S3 tokenizer itself.
    """
    from s3tokenizer.utils import _mel_filters

    window = _s3_window(waveform.device)
    spectrum = torch.stft(waveform, 400, 160, window=window, return_complex=False)
    power = spectrum[..., :-1, :].square().sum(dim=-1)
    mel = _mel_filters(waveform.device, 128) @ power
    log = mel.clamp_min(1e-10).log10()
    return (torch.maximum(log, log.max() - 8.0) + 4.0) / 4.0


class PaperFrontend:
    def __init__(self, device, s3_root, dsp_device=None):
        import s3tokenizer

        self.device = torch.device(device)
        self.dsp_device = torch.device(dsp_device or device)
        self.s3 = s3tokenizer.load_model("speech_tokenizer_v1", download_root=str(s3_root))
        self.s3 = self.s3.eval().requires_grad_(False).to(self.device)
        self.resampler = torchaudio.transforms.Resample(24000, 16000).to(self.dsp_device)

    @torch.no_grad()
    def __call__(self, pairs):
        import s3tokenizer

        clean, degraded, semantic = [], [], []
        for pair in pairs:
            wave = pair["clean"].to(self.dsp_device)
            noisy = pair["degraded"].to(self.dsp_device)
            clean.append(get_bigvgan_mel_spectrogram(wave[None])[0].T)
            degraded.append(get_bigvgan_mel_spectrogram(noisy[None])[0].T)
            semantic.append(s3_log_mel_real(self.resampler(wave)))
        mel, lengths = s3tokenizer.padding(semantic)
        tokens, token_lengths = self.s3.quantize(mel.to(self.device), lengths.to(self.device))
        tokens = tokens.long()
        valid = torch.arange(tokens.shape[1], device=self.device)[None] < token_lengths[:, None]
        if ((tokens[valid] < 0) | (tokens[valid] >= 4096)).any():
            raise ValueError("S3-v1 token outside [0,4096)")
        tokens = tokens.masked_fill(~valid, -1)
        batch = {
            "inp": pad_sequence(clean, batch_first=True).to(self.device),
            "noisy_inp": pad_sequence(degraded, batch_first=True).to(self.device),
            "text": tokens,
            "lens": torch.tensor([x.shape[0] for x in clean], device=self.device),
        }
        if not torch.isfinite(batch["inp"]).all() or not torch.isfinite(batch["noisy_inp"]).all():
            raise ValueError("Nonfinite mel features")
        return batch
