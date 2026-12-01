"""LongCat semantic-token frontend for the SenSE CFM trainer.

The CFM still predicts 24 kHz BigVGAN Mel frames.  Only its discrete semantic
condition is replaced: clean 24 kHz audio is resampled to LongCat's native
16 kHz input and passed through the frozen LongCat semantic tokenizer.  The
acoustic codec encoder/quantizers are intentionally not constructed.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence

LONGCAT_SAMPLE_RATE = 16000
LONGCAT_CODEBOOK_SIZE = 8192
LONGCAT_TOKEN_RATE = 1000.0 / 60.0
LONGCAT_WAVEFORM_SCALE = 32767.0
LONGCAT_WAVEFORM_CONVENTION = "official_pcm16_float"


def validate_longcat_waveform_config(config):
    """Reject unversioned/legacy CFM configs instead of silently changing tokens."""
    if (config.get("waveform_convention") != LONGCAT_WAVEFORM_CONVENTION
            or config.get("waveform_scale") != LONGCAT_WAVEFORM_SCALE):
        raise ValueError(
            "LongCat CFM requires waveform_convention=official_pcm16_float and "
            "waveform_scale=32767.0. Legacy unscaled checkpoints are invalid; "
            "use a newly trained official-amplitude CFM."
        )


@torch.no_grad()
def encode_official_longcat_semantics(tokenizer, waveforms, lengths):
    """Normalized 16kHz float audio -> official PCM-scale semantic labels.

    Match LongCatAudioCodecEncoder.get_semantic_codes_with_lengths and the
    Dream target's 960-sample right padding. Never scale the CFM Mel waveform.
    """
    if waveforms.ndim != 2 or not waveforms.is_floating_point():
        raise ValueError("Expected normalized floating-point waveforms [B,T]")
    width = waveforms.shape[-1]
    if width == 0:
        raise ValueError("Empty LongCat waveform")
    padding = (-width) % 960
    if padding:
        waveforms = torch.nn.functional.pad(waveforms, (0, padding))
    return tokenizer(waveforms.float() * LONGCAT_WAVEFORM_SCALE, lengths)


@contextlib.contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _load_semantic_tokenizer(longcat_root: Path, checkpoint: Path, device: torch.device):
    """Construct only ``WavToLabel`` and load its namespaced checkpoint keys."""

    root = longcat_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"LongCat repository not found: {root}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"LongCat encoder checkpoint not found: {checkpoint}")
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)

    # The official tokenizer config stores a repository-relative model config.
    # Keep the chdir local to construction so the training process keeps its
    # project working directory for data/config resolution.
    with _working_directory(root):
        from semantic_tokenizer_general.encoder import WavToLabel

        tokenizer = WavToLabel(
            semantic_tokenizer_type="LongCatAudioCodec_semantic_tokenizer"
        )

    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    semantic_state = {}
    for key, value in state.items():
        prefix = "semantic_tokenizer."
        if not key.startswith(prefix):
            continue
        key = key[len(prefix) :]
        # The released checkpoint contains two feature-extractor aliases. The
        # official tokenizer object uses the default fbank/CMVN branch.
        default_prefix = "gpu_feature.fbank_cmvn_default."
        if key.startswith(default_prefix):
            key = "feature_extractor." + key[len(default_prefix) :]
            semantic_state[key] = value
        elif not key.startswith("gpu_feature."):
            semantic_state[key] = value
    del state
    missing, unexpected = tokenizer.load_state_dict(semantic_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "LongCat semantic checkpoint mismatch: "
            f"missing={missing[:8]} unexpected={unexpected[:8]}"
        )
    tokenizer = tokenizer.eval().to(device)
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)
    return tokenizer


class LongCatSemanticFrontend:
    """Extract BigVGAN Mel plus frozen LongCat semantic token conditions."""

    tokenizer_name = "longcat_semantic"
    sample_rate = LONGCAT_SAMPLE_RATE
    codebook_size = LONGCAT_CODEBOOK_SIZE
    token_rate = LONGCAT_TOKEN_RATE
    waveform_scale = LONGCAT_WAVEFORM_SCALE
    waveform_convention = LONGCAT_WAVEFORM_CONVENTION

    def __init__(
        self,
        device: torch.device | str,
        longcat_root: str | Path,
        checkpoint: str | Path,
        dsp_device: torch.device | str | None = None,
        semantic_source: str = "clean",
    ) -> None:
        if semantic_source not in ("clean", "noisy"):
            raise ValueError("semantic_source must be clean or noisy")
        self.semantic_source = semantic_source
        self.device = torch.device(device)
        self.dsp_device = torch.device(dsp_device or device)
        self.longcat_root = Path(longcat_root).expanduser().resolve()
        checkpoint_override = os.environ.get("LONGCAT_SEMANTIC_CHECKPOINT")
        self.checkpoint = Path(checkpoint_override or checkpoint).expanduser().resolve()
        self.resampler = torchaudio.transforms.Resample(
            24000, LONGCAT_SAMPLE_RATE
        ).to(self.dsp_device)
        self.tokenizer = _load_semantic_tokenizer(
            self.longcat_root, self.checkpoint, self.device
        )

    @torch.no_grad()
    def __call__(self, pairs):
        from sense.model.paper_frontend import _bigvgan_mel_batch

        clean_waves = [pair["clean"].to(self.dsp_device) for pair in pairs]
        noisy_waves = [pair["degraded"].to(self.dsp_device) for pair in pairs]
        clean = _bigvgan_mel_batch(clean_waves)
        degraded = _bigvgan_mel_batch(noisy_waves)

        semantic_waves = noisy_waves if self.semantic_source == "noisy" else clean_waves
        semantic16 = [self.resampler(wave) for wave in semantic_waves]
        semantic_input = pad_sequence(semantic16, batch_first=True)
        semantic_lengths = torch.tensor(
            [int(wave.shape[-1]) for wave in semantic16],
            dtype=torch.long,
            device=self.dsp_device,
        )
        tokens, token_lengths, _, _ = encode_official_longcat_semantics(
            self.tokenizer, semantic_input, semantic_lengths
        )
        tokens = tokens.to(self.device, dtype=torch.long)
        token_lengths = token_lengths.to(self.device, dtype=torch.long)
        valid = torch.arange(tokens.shape[1], device=self.device)[None] < token_lengths[:, None]
        if ((tokens[valid] < 0) | (tokens[valid] >= self.codebook_size)).any():
            raise ValueError(
                f"LongCat semantic token outside [0,{self.codebook_size})"
            )
        tokens = tokens.masked_fill(~valid, -1)

        batch = {
            "inp": pad_sequence(clean, batch_first=True).to(self.device),
            "noisy_inp": pad_sequence(degraded, batch_first=True).to(self.device),
            "text": tokens,
            "lens": torch.tensor(
                [x.shape[0] for x in clean], dtype=torch.long, device=self.device
            ),
        }
        if not torch.isfinite(batch["inp"]).all() or not torch.isfinite(batch["noisy_inp"]).all():
            raise ValueError("Nonfinite Mel features")
        return batch
