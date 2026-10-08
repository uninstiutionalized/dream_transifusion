# enhance_dream/wavtokenizer_codec.py

from __future__ import annotations

import torch

from enhance_dream.device import resolve_device
import soundfile as sf

from online_degrade_pairs.audio_file_dataset import convert_channels, load_audio


class WavTokenizerCodec:
    """
    WavTokenizer wrapper.

    Assumption:
    - You have cloned https://github.com/jishengpeng/WavTokenizer
    - Its root is already in PYTHONPATH
    - You use 24k / 75 token-per-second checkpoint, e.g. WavTokenizer-small-320-24k-4096
    """

    def __init__(
        self,
        config_path: str,
        ckpt_path: str,
        device: str | torch.device = "auto",
        sample_rate: int = 24000,
        bandwidth_id: int = 0,
    ):
        from encoder.utils import convert_audio
        from decoder.pretrained import WavTokenizer

        self.convert_audio = convert_audio
        self.sample_rate = sample_rate
        self.device = resolve_device(device)
        self.bandwidth_id = torch.tensor([bandwidth_id], device=self.device)

        self.model = WavTokenizer.from_pretrained0802(config_path, ckpt_path)
        self.model = self.model.to(self.device).eval()

        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def load_wav(self, path: str) -> torch.Tensor:
        wav, sr = load_audio(path)
        wav = convert_channels(wav, 1)
        wav = self.convert_audio(wav, sr, self.sample_rate, 1)
        return wav.to(self.device)

    @torch.no_grad()
    def encode_wav(self, wav: torch.Tensor) -> torch.LongTensor:
        """
        Args:
            wav: [B, T] or [1, T]

        Returns:
            codes: [B, L] int64

        WavTokenizer official examples return discrete_code after encode_infer().
        In many checkpoints discrete_code shape may be [n_q, B, L] or [B, L].
        Since WavTokenizer75 is single quantizer, we squeeze the quantizer dim.
        """
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        elif wav.dim() == 3:
            wav = wav.mean(dim=1)
        if wav.dim() != 2:
            raise ValueError(f"Expected wav shape [B, T] or [B, C, T], got {tuple(wav.shape)}")
        wav = wav.to(self.device, dtype=torch.float32)

        _, discrete_code = self.model.encode_infer(
            wav,
            bandwidth_id=self.bandwidth_id,
        )

        codes = discrete_code.long()

        # Common official comment: audio_tokens [n_q, 1, t] / [n_q, t]
        # For single-quantizer WavTokenizer, n_q = 1.
        if codes.dim() == 3:
            # [n_q, B, L] -> [B, L]
            if codes.shape[0] == 1:
                codes = codes[0]
            # [B, n_q, L] -> [B, L]
            elif codes.shape[1] == 1:
                codes = codes[:, 0]
            else:
                raise ValueError(f"Unexpected multi-quantizer code shape: {codes.shape}")

        if codes.dim() == 2:
            return codes

        if codes.dim() == 1:
            return codes.unsqueeze(0)

        raise ValueError(f"Unexpected WavTokenizer code shape: {codes.shape}")

    @torch.no_grad()
    def decode_codes(self, codes: torch.LongTensor) -> torch.Tensor:
        """
        Args:
            codes: [B, L] or [L]

        Returns:
            wav: [B, T] or [1, T]
        """
        if codes.dim() == 1:
            codes = codes.unsqueeze(0)

        codes = codes.to(self.device).long()

        # WavTokenizer expects [n_q, B, L] or [n_q, L].
        audio_tokens = codes.unsqueeze(0)  # [1, B, L]

        features = self.model.codes_to_features(audio_tokens)
        wav = self.model.decode(features, bandwidth_id=self.bandwidth_id)
        return wav

    @torch.no_grad()
    def reconstruct_file(self, in_path: str, out_path: str):
        wav = self.load_wav(in_path)
        codes = self.encode_wav(wav)
        rec = self.decode_codes(codes)
        # torchaudio.save routes through TorchCodec in recent releases; its
        # optional FFmpeg runtime is not needed for the PCM WAV files here.
        sf.write(out_path, rec.detach().cpu().squeeze(0).numpy(), self.sample_rate, subtype='PCM_16')
