"""Compatibility wrapper for the shared real-STFT NPU frontend."""

from enhance_dream.npu_spectral import NPUAudioFrontend


class SpectralFrontend(NPUAudioFrontend):
    """Keep the historical Transfusion frontend import/API stable."""

    def resample(self, wave, source_rate=24000, target_rate=16000):
        """Historical 24 kHz -> 16 kHz shorthand."""
        return super().resample(wave, source_rate, target_rate)

    def log_mel(self, wave16, kind):
        if kind == "whisper":
            return self.whisper_log_mel(wave16)
        if kind == "s3":
            return self.s3_log_mel(wave16)
        raise ValueError(f"Unknown log-Mel kind: {kind!r}")

    def mel(self, wave24):
        return self.bigvgan_mel(wave24)


__all__ = ["SpectralFrontend"]
