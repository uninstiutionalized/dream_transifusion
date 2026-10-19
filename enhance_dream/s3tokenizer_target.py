# enhance_dream/s3tokenizer_target.py
"""S3Tokenizer v1 (50 Hz) target encoder for Dream-GSR training labels.

Accepts project waveforms at ``sample_rate`` (default 24 kHz), resamples to
16 kHz internally, and returns discrete codes in ``[0, codebook_size)``.
"""

from __future__ import annotations

from pathlib import Path

import torch

from enhance_dream.device import resolve_device
import torchaudio

S3_ENCODER_SAMPLE_RATE = 16000
S3_V1_CODEBOOK_SIZE = 4096
S3_V1_TOKEN_RATE = 50.0
DEFAULT_S3_MODEL_NAME = "speech_tokenizer_v1"
DEFAULT_S3_DOWNLOAD_ROOT = (
    "/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/s3tokenizer"
)


class S3TokenizerTarget:
    """TargetTokenizer implementation backed by ``s3tokenizer`` v1 50 Hz."""

    backend_name = "s3_sense"

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_S3_MODEL_NAME,
        download_root: str | Path | None = DEFAULT_S3_DOWNLOAD_ROOT,
        device: str | torch.device = "auto",
        sample_rate: int = 24000,
        codebook_size: int = S3_V1_CODEBOOK_SIZE,
        token_rate: float = S3_V1_TOKEN_RATE,
        encoder_sample_rate: int = S3_ENCODER_SAMPLE_RATE,
        model: torch.nn.Module | None = None,
    ):
        if model_name != "speech_tokenizer_v1":
            raise ValueError(
                f"Unsupported S3 model_name={model_name!r}; "
                "SenSE CFM checkpoint expects speech_tokenizer_v1 (50 Hz, 4096)."
            )
        if codebook_size != S3_V1_CODEBOOK_SIZE:
            raise ValueError(
                f"codebook_size={codebook_size} incompatible with speech_tokenizer_v1 "
                f"(expected {S3_V1_CODEBOOK_SIZE})"
            )

        self.model_name = model_name
        self.download_root = None if download_root is None else str(download_root)
        self.device = resolve_device(device)
        self.sample_rate = int(sample_rate)
        self.encoder_sample_rate = int(encoder_sample_rate)
        self.codebook_size = int(codebook_size)
        self.token_rate = float(token_rate)
        self._resamplers: dict[tuple[int, int], torchaudio.transforms.Resample] = {}
        self._npu_frontend = None

        if model is not None:
            self.model = model.to(self.device)
        else:
            import s3tokenizer

            root = self.download_root
            if root is not None and not Path(root).is_dir():
                raise FileNotFoundError(f"S3Tokenizer download_root not found: {root}")
            self.model = s3tokenizer.load_model(model_name, download_root=root).to(self.device)

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def _get_resampler(self, source_rate: int) -> torchaudio.transforms.Resample | None:
        if source_rate == self.encoder_sample_rate:
            return None
        key = (source_rate, self.encoder_sample_rate)
        resampler = self._resamplers.get(key)
        if resampler is None:
            resampler = torchaudio.transforms.Resample(source_rate, self.encoder_sample_rate)
            resampler = resampler.to(self.device)
            self._resamplers[key] = resampler
        return resampler

    def _to_mono_batch(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        elif wav.dim() == 3:
            wav = wav.mean(dim=1)
        if wav.dim() != 2:
            raise ValueError(f"Expected wav shape [B, T] or [B, C, T], got {tuple(wav.shape)}")
        return wav.to(device=self.device, dtype=torch.float32)

    def _resample_to_encoder_rate(self, wav: torch.Tensor, source_rate: int) -> torch.Tensor:
        if int(source_rate) == self.encoder_sample_rate:
            return wav
        if self.device.type == "npu":
            if self._npu_frontend is None:
                from enhance_dream.npu_spectral import NPUAudioFrontend

                self._npu_frontend = NPUAudioFrontend(self.device)
            return self._npu_frontend.resample(wav, source_rate, self.encoder_sample_rate)
        resampler = self._get_resampler(source_rate)
        if resampler is None:
            return wav
        return resampler(wav)

    @torch.no_grad()
    def encode_wav_with_lengths(
        self,
        wav: torch.Tensor,
        *,
        sample_rate: int | None = None,
        valid_lengths: torch.LongTensor | None = None,
    ) -> tuple[torch.LongTensor, torch.LongTensor]:
        """
        Encode waveforms to S3 codes.

        Args:
            wav: ``[B, T]`` (or ``[T]`` / ``[B, C, T]``) at ``sample_rate``
                (defaults to ``self.sample_rate``, typically 24 kHz).
            sample_rate: optional override of the input waveform rate.
            valid_lengths: optional ``[B]`` valid sample counts before right-padding.

        Returns:
            codes: ``[B, L]`` int64 in ``[0, codebook_size)``
            lengths: ``[B]`` valid token counts (padding excluded)
        """
        import s3tokenizer

        source_rate = int(self.sample_rate if sample_rate is None else sample_rate)
        wav = self._to_mono_batch(wav)
        input_samples = int(wav.shape[-1])
        wav = self._resample_to_encoder_rate(wav, source_rate)

        row_limits = None
        if valid_lengths is not None:
            scaled = valid_lengths.to(device=wav.device, dtype=torch.float32)
            if input_samples > 0 and wav.shape[-1] != input_samples:
                scaled = scaled * float(wav.shape[-1]) / float(input_samples)
            row_limits = torch.clamp(scaled.round().long(), min=1, max=wav.shape[-1])

        # Keep the frozen encoder and its real-STFT frontend on the NPU.  The
        # CPU path remains available for portable preprocessing and serves as
        # the numerical reference in parity tests.
        npu_frontend = None
        if self.device.type == "npu":
            if self._npu_frontend is None:
                from enhance_dream.npu_spectral import NPUAudioFrontend

                self._npu_frontend = NPUAudioFrontend(self.device)
            npu_frontend = self._npu_frontend
            frontend_wav = wav
        else:
            frontend_wav = wav.cpu()
        mels = []
        for index, row in enumerate(frontend_wav):
            if row_limits is not None:
                row = row[: int(row_limits[index])]
            if npu_frontend is not None:
                mel = npu_frontend.s3_log_mel(row)
            else:
                mel = s3tokenizer.log_mel_spectrogram(row, device=frontend_wav.device)
            if mel.dim() != 2 or mel.shape[0] != 128:
                raise ValueError(f"Unexpected S3 mel shape: {tuple(mel.shape)}")
            mels.append(mel)

        mel_batch, mel_lens = s3tokenizer.padding(mels)
        codes, code_lens = self.model.quantize(
            mel_batch.to(self.device),
            mel_lens.to(self.device),
        )
        codes = codes.long()
        code_lens = code_lens.long()

        if codes.dim() != 2:
            raise ValueError(f"Unexpected S3 code shape: {tuple(codes.shape)}")
        if (codes < 0).any() or (codes >= self.codebook_size).any():
            raise ValueError(
                f"S3 codes out of range [0, {self.codebook_size}): "
                f"min={int(codes.min())} max={int(codes.max())}"
            )
        if (code_lens <= 0).any() or (code_lens > codes.shape[1]).any():
            raise ValueError(f"Invalid S3 code lengths: {code_lens.tolist()}")

        return codes, code_lens
    @torch.no_grad()
    def encode_wav(
        self,
        wav: torch.Tensor,
        *,
        sample_rate: int | None = None,
        require_equal_lengths: bool = True,
    ) -> torch.LongTensor:
        """Encode to ``[B, L]`` codes.

        For fixed-length training batches, ``require_equal_lengths=True`` (default)
        asserts every row shares the same valid token length and crops to it.
        """
        codes, code_lens = self.encode_wav_with_lengths(wav, sample_rate=sample_rate)
        if require_equal_lengths:
            unique_lens = torch.unique(code_lens)
            if unique_lens.numel() != 1:
                raise ValueError(
                    "S3TokenizerTarget.encode_wav requires equal token lengths in a batch "
                    f"when require_equal_lengths=True; got {code_lens.tolist()}"
                )
            length = int(unique_lens.item())
            return codes[:, :length]

        # Variable-length: keep padded rectangular tensor; callers must use lengths.
        return codes
