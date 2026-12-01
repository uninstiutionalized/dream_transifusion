"""NPU-native audio frontends used by Dream-GSR.

The Ascend path deliberately uses the real-valued output of ``torch.stft``.
This avoids the complex ``abs`` implementation which was the reason the old
frontends copied every waveform to the host.  Filter banks are constructed
once on the CPU (they are fixed model constants) and are copied to the target
device; no per-batch waveform or feature tensor crosses the device boundary.

The implementation keeps the reference parameters explicit.  In particular,
Whisper/S3 discard the final STFT frame and normalize each utterance using its
own maximum, while BigVGAN uses magnitude (rather than power) and its original
384-sample reflection padding.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torchaudio
from torch.nn import functional as F


_RESAMPLER_CACHE: dict[tuple[str, int, int], "NPUResampler"] = {}


class NPUResampler:
    """Polyphase resampling with the torchaudio kernel and NPU matmul.

    ``torchaudio.transforms.Resample`` is used only while constructing the
    fixed sinc kernel.  Applying that kernel through ``unfold`` and matmul
    keeps the actual waveform operation on the selected device and avoids the
    CANN convolution precision path that previously made the custom frontend
    differ from the CPU reference.
    """

    def __init__(self, source_rate: int, target_rate: int, device: torch.device):
        self.source_rate = int(source_rate)
        self.target_rate = int(target_rate)
        self.device = torch.device(device)
        self._identity = self.source_rate == self.target_rate
        if self._identity:
            self.kernel = None
            self.stride = 1
            self.width = 0
            return

        reference = torchaudio.transforms.Resample(
            self.source_rate, self.target_rate, dtype=torch.float32
        ).cpu()
        # torchaudio's public ``orig_freq``/``new_freq`` fields are the full
        # rates; its internal convolution uses their gcd-reduced values.
        gcd = math.gcd(self.source_rate, self.target_rate)
        self.stride = self.source_rate // gcd
        self.target_reduced = self.target_rate // gcd
        self.width = int(reference.width)
        kernel = reference.kernel[:, 0].contiguous()
        self.kernel = kernel.to(self.device, dtype=torch.float32)

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if self._identity:
            return waveform
        if waveform.shape[-1] == 0:
            return waveform[..., :0]
        if waveform.device != self.device:
            waveform = waveform.to(self.device)
        original_shape = waveform.shape
        flat = waveform.reshape(-1, original_shape[-1]).to(torch.float32)
        # This is the padding used by torchaudio's sinc resampler.  Keeping it
        # explicit also makes the output length independent of batch padding.
        frames = F.pad(flat, (self.width, self.width + self.stride)).unfold(
            -1, self.kernel.shape[-1], self.stride
        )
        with torch.autocast(device_type=self.device.type, enabled=False):
            values = torch.matmul(frames, self.kernel.transpose(0, 1))
        values = values.reshape(flat.shape[0], -1)
        expected = (flat.shape[-1] * self.target_rate + self.source_rate - 1) // self.source_rate
        values = values[..., :expected]
        return values.reshape(*original_shape[:-1], expected)


def get_npu_resampler(
    source_rate: int, target_rate: int, device: torch.device | str
) -> NPUResampler:
    """Return a process-local cached fixed NPU sinc resampler."""

    resolved = torch.device(device)
    key = (str(resolved), int(source_rate), int(target_rate))
    resampler = _RESAMPLER_CACHE.get(key)
    if resampler is None:
        resampler = NPUResampler(source_rate, target_rate, resolved)
        _RESAMPLER_CACHE[key] = resampler
    return resampler


class NPUAudioFrontend:
    """Shared real-STFT frontend for Dream, S3 and SenSE CFM."""

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "npu", "cuda"}:
            raise ValueError(f"Unsupported spectral device: {self.device}")
        self._resamplers: dict[tuple[int, int], NPUResampler] = {}
        self._windows: dict[tuple[int, torch.dtype], torch.Tensor] = {}
        self._filters: dict[tuple[Any, ...], torch.Tensor] = {}

        # These imports are intentionally initialization-only.  Constructing
        # a fixed filter bank on CPU is not a data-path fallback.
        from librosa.filters import mel as librosa_mel
        from whisper.audio import mel_filters
        from s3tokenizer.utils import _mel_filters

        self._whisper_filters = mel_filters("cpu", 128).to(self.device, dtype=torch.float32)
        self._s3_filters = _mel_filters("cpu", 128).to(self.device, dtype=torch.float32)
        bigvgan = librosa_mel(
            sr=24000, n_fft=1024, n_mels=100, fmin=0, fmax=None
        )
        self._bigvgan_filters = torch.from_numpy(bigvgan).to(self.device, dtype=torch.float32)

    def resample(self, waveform: torch.Tensor, source_rate: int, target_rate: int) -> torch.Tensor:
        source_rate, target_rate = int(source_rate), int(target_rate)
        if source_rate == target_rate:
            return waveform
        key = (source_rate, target_rate)
        resampler = self._resamplers.get(key)
        if resampler is None:
            resampler = NPUResampler(source_rate, target_rate, self.device)
            self._resamplers[key] = resampler
        return resampler(waveform)

    def _window(self, win_length: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        key = (int(win_length), dtype)
        window = self._windows.get(key)
        if window is None:
            # CANN versions differ in support for hann_window's NPU factory;
            # creating this constant on CPU once is safe and avoids a runtime
            # fallback for every utterance.
            window = torch.hann_window(int(win_length), dtype=dtype).to(self.device)
            self._windows[key] = window
        return window

    def _stft_power(
        self,
        waveform: torch.Tensor,
        *,
        n_fft: int,
        hop_length: int,
        win_length: int,
        center: bool,
        pad_mode: str = "reflect",
        drop_last: bool = False,
    ) -> torch.Tensor:
        # Frontends are reference FP32 DSP.  Do not let a model-level BF16
        # autocast silently change STFT, magnitude, or Mel filter arithmetic.
        with torch.autocast(device_type=self.device.type, enabled=False):
            return self._stft_power_impl(
                waveform,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                center=center,
                pad_mode=pad_mode,
                drop_last=drop_last,
            )

    def _stft_power_impl(
        self,
        waveform: torch.Tensor,
        *,
        n_fft: int,
        hop_length: int,
        win_length: int,
        center: bool,
        pad_mode: str = "reflect",
        drop_last: bool = False,
    ) -> torch.Tensor:
        waveform = waveform.to(self.device, dtype=torch.float32)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError(f"Expected waveform [B,T], got {tuple(waveform.shape)}")
        spec = torch.stft(
            waveform,
            int(n_fft),
            hop_length=int(hop_length),
            win_length=int(win_length),
            window=self._window(int(win_length)),
            center=bool(center),
            pad_mode=pad_mode,
            normalized=False,
            onesided=True,
            return_complex=False,
        )
        if drop_last:
            spec = spec[..., :-1, :]
        return spec.square().sum(dim=-1)

    def mel_spectrogram(
        self,
        waveform: torch.Tensor,
        *,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        win_length: int,
        n_mels: int,
        f_min: float = 0.0,
        f_max: float | None = None,
        power: float = 2.0,
        center: bool = True,
    ) -> torch.Tensor:
        """Torchaudio MelSpectrogram-compatible output on the target device."""
        single = waveform.ndim == 1
        waveform = waveform.to(self.device, dtype=torch.float32)
        key = (
            "torchaudio", int(sample_rate), int(n_fft), int(win_length), int(n_mels),
            float(f_min), None if f_max is None else float(f_max), float(power),
        )
        filters = self._filters.get(key)
        if filters is None:
            reference = torchaudio.transforms.MelSpectrogram(
                sample_rate=int(sample_rate), n_fft=int(n_fft), win_length=int(win_length),
                hop_length=int(hop_length), n_mels=int(n_mels), f_min=float(f_min),
                f_max=f_max, center=bool(center), power=float(power),
            ).cpu()
            # MelScale stores [frequency, mel]; matmul below expects [mel, frequency].
            filters = reference.mel_scale.fb.transpose(0, 1).contiguous().to(
                self.device, dtype=torch.float32
            )
            self._filters[key] = filters
        power_spec = self._stft_power(
            waveform, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
            center=center,
        )
        if float(power) == 1.0:
            power_spec = power_spec.clamp_min(0.0).sqrt()
        elif float(power) != 2.0:
            power_spec = (power_spec + 1e-12).pow(float(power) / 2.0)
        with torch.autocast(device_type=self.device.type, enabled=False):
            output = torch.matmul(filters, power_spec)
        return output[0] if single else output

    def bigvgan_mel(
        self,
        waveform: torch.Tensor,
        *,
        n_fft: int = 1024,
        n_mels: int = 100,
        sample_rate: int = 24000,
        hop_length: int = 256,
        win_length: int = 1024,
        f_min: float = 0.0,
        f_max: float | None = None,
    ) -> torch.Tensor:
        single = waveform.ndim == 1
        waveform = waveform.to(self.device, dtype=torch.float32)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        padding = (int(n_fft) - int(hop_length)) // 2
        padded = F.pad(waveform.unsqueeze(1), (padding, padding), mode="reflect").squeeze(1)
        key = (
            "bigvgan", int(sample_rate), int(n_fft), int(n_mels), int(hop_length),
            int(win_length), float(f_min), None if f_max is None else float(f_max),
        )
        filters = self._filters.get(key)
        if filters is None:
            if key == ("bigvgan", 24000, 1024, 100, 256, 1024, 0.0, None):
                filters = self._bigvgan_filters
            else:
                from librosa.filters import mel as librosa_mel

                matrix = librosa_mel(
                    sr=int(sample_rate), n_fft=int(n_fft), n_mels=int(n_mels),
                    fmin=float(f_min), fmax=f_max,
                )
                filters = torch.from_numpy(matrix).to(self.device, dtype=torch.float32)
            self._filters[key] = filters
        magnitude = self._stft_power(
            padded, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
            center=False,
        ).add_(1e-9).sqrt_()
        with torch.autocast(device_type=self.device.type, enabled=False):
            output = torch.matmul(filters, magnitude).clamp_min(1e-5).log()
        return output[0] if single else output

    def _reference_log_mel(
        self, waveform: torch.Tensor, filters: torch.Tensor
    ) -> torch.Tensor:
        single = waveform.ndim == 1
        power = self._stft_power(
            waveform, n_fft=400, hop_length=160, win_length=400,
            center=True, drop_last=True,
        )
        with torch.autocast(device_type=self.device.type, enabled=False):
            values = torch.matmul(filters, power).clamp_min(1e-10).log10()
            peak = values.amax(dim=(-2, -1), keepdim=True)
            output = (torch.maximum(values, peak - 8.0) + 4.0) / 4.0
        return output[0] if single else output

    def whisper_log_mel(self, waveform: torch.Tensor, n_mels: int = 128) -> torch.Tensor:
        # Whisper checkpoints shipped by this project use 128 bands.  Keep a
        # dynamic branch for small fixtures and future checkpoints without
        # changing the production filter bank.
        if int(n_mels) == 128:
            filters = self._whisper_filters
        else:
            from whisper.audio import mel_filters

            filters = mel_filters("cpu", int(n_mels)).to(self.device, dtype=torch.float32)
        return self._reference_log_mel(waveform, filters)

    def s3_log_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        return self._reference_log_mel(waveform, self._s3_filters)

    @torch.no_grad()
    def __call__(self, wav, clean, lengths):
        """Match ``enhance_joint_cfm.spectral.SpectralFrontend`` contract."""
        wav = wav.to(self.device, dtype=torch.float32)
        clean = None if clean is None else clean.to(self.device, dtype=torch.float32)
        if wav.ndim == 3:
            wav = wav.mean(dim=1)
            if clean is not None:
                clean = clean.mean(dim=1)
        result = {name: [None] * len(lengths) for name in ("whisper", "s3", "noisy", "clean")}
        groups = {}
        for index, length in enumerate(lengths):
            groups.setdefault(int(length), []).append(index)
        for length, rows in groups.items():
            index = torch.tensor(rows, device=self.device, dtype=torch.long)
            source = F.pad(wav.index_select(0, index)[:, :length], (0, max(0, 1024 - length)))
            noisy = self.bigvgan_mel(source).transpose(1, 2)
            whisper = self.whisper_log_mel(self.resample(source, 24000, 16000))
            for j, row in enumerate(rows):
                result["noisy"][row] = noisy[j]
                result["whisper"][row] = whisper[j]
            if clean is not None:
                target = F.pad(clean.index_select(0, index)[:, :length], (0, max(0, 1024 - length)))
                clean_mel = self.bigvgan_mel(target).transpose(1, 2)
                s3 = self.s3_log_mel(self.resample(target, 24000, 16000))
                for j, row in enumerate(rows):
                    result["clean"][row] = clean_mel[j]
                    result["s3"][row] = s3[j]
        return result


__all__ = ["NPUAudioFrontend", "NPUResampler", "get_npu_resampler"]
