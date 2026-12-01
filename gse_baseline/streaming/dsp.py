"""Incremental CPU FFT/OLA with fixed-size history, matching model windows.

Centered STFT is implemented with delayed emission, never future-data access.
Reflect padding is restricted to the utterance boundaries. No full-signal gain
normalization or per-packet amplitude normalization is performed.
"""
import numpy as np
import torch
import soxr


class SpectralStream:
    def __init__(self, n_fft, hop, window, center, frame_fn, normalized=False):
        self.n_fft, self.hop = n_fft, hop
        self.window = window.cpu().float()
        self.center = center
        self.frame_fn = frame_fn
        self.norm = 'ortho' if normalized else 'backward'
        self.reset()

    def reset(self):
        self.tail = torch.empty(0)
        self.recent = torch.empty(0)
        self.total = 0
        self.frames = 0
        self.started = not self.center
        self.skip = self.n_fft // 2 if self.center else 0
        self.emitted = 0
        self.ola = torch.zeros(self.n_fft)
        self.weight = torch.zeros(self.n_fft)
        self.finished = False

    def _emit(self, n):
        y = self.ola[:n] / self.weight[:n].clamp_min(1e-8)
        self.ola = torch.cat((self.ola[n:], torch.zeros(n)))
        self.weight = torch.cat((self.weight[n:], torch.zeros(n)))
        skip = min(self.skip, n)
        self.skip -= skip
        y = y[skip:]
        self.emitted += y.numel()
        return y

    def _frames(self):
        outputs = []
        while self.tail.numel() >= self.n_fft:
            spec = torch.fft.rfft(self.tail[:self.n_fft] * self.window, norm=self.norm)
            enhanced = self.frame_fn(spec)
            if enhanced.device.type != 'cpu':
                raise RuntimeError('spectral output must return to CPU for synthesis')
            frame = torch.fft.irfft(enhanced, n=self.n_fft, norm=self.norm) * self.window
            self.ola += frame
            self.weight += self.window.square()
            self.tail = self.tail[self.hop:]
            self.frames += 1
            outputs.append(self._emit(self.hop))
        return torch.cat(outputs) if outputs else torch.empty(0)

    def process(self, x):
        if self.finished:
            raise RuntimeError('reset before processing another utterance')
        x = torch.as_tensor(x, dtype=torch.float32).flatten().cpu()
        self.total += x.numel()
        self.recent = torch.cat((self.recent, x))[-self.n_fft:]
        self.tail = torch.cat((self.tail, x))
        if not self.started:
            half = self.n_fft // 2
            if self.tail.numel() <= half:
                return torch.empty(0)
            self.tail = torch.cat((self.tail[1:half+1].flip(0), self.tail))
            self.started = True
        return self._frames()

    def flush(self):
        if self.finished:
            raise RuntimeError('flush may only be called once')
        self.finished = True
        if not self.total:
            return torch.empty(0)
        remaining = self.total - self.emitted
        if self.center:
            half = self.n_fft // 2
            # Reflection also supports very short utterances via repeated reflection.
            if not self.started:
                a = np.pad(self.tail.numpy(), (half, half), mode='reflect')
                self.tail = torch.from_numpy(a.copy())
                self.started = True
            else:
                a = np.pad(self.recent.numpy(), (0, half), mode='reflect')[-half:]
                self.tail = torch.cat((self.tail, torch.from_numpy(a.copy())))
        elif self.tail.numel():
            self.tail = torch.nn.functional.pad(self.tail, (0, self.n_fft-self.tail.numel()))
        out = self._frames()
        # Everything remaining in OLA is final after the last frame.
        if out.numel() < remaining:
            out = torch.cat((out, self._emit(min(self.n_fft, remaining-out.numel()))))
        if out.numel() < remaining:
            raise RuntimeError('incomplete synthesis at end of stream')
        return out[:remaining]


class AudioStream:
    """Only new input enters process(); model and resampler histories persist."""
    def __init__(self, adapter, input_sr):
        self.adapter = adapter
        self.input_sr = input_sr
        self.output_sr = adapter.sample_rate
        self.reset()

    def reset(self):
        self.adapter.reset()
        self.resampler = (soxr.ResampleStream(self.input_sr, self.output_sr, 1,
                           dtype='float32', quality='HQ')
                          if self.input_sr != self.output_sr else None)
        self.dsp = self.adapter.make_dsp()

    def process(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        if self.resampler is not None:
            x = self.resampler.resample_chunk(x, last=False)
        return self.dsp.process(x).numpy()

    def flush(self):
        out = []
        if self.resampler is not None:
            out.append(self.dsp.process(self.resampler.resample_chunk(np.empty(0, np.float32), last=True)))
        out.append(self.dsp.flush())
        return torch.cat(out).numpy()
