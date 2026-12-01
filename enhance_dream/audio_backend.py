# enhance_dream/audio_backend.py
"""Pluggable audio target tokenizer / waveform decoder backends.

Backends:
- ``wavtokenizer``: full encode + decode via ``WavTokenizerCodec`` (default)
- ``s3_sense``: S3 v1 target encode + frozen SenSE CFM / BigVGAN decode
- ``longcat_semantic``: LongCat 8192-way semantic target encoder (train-only)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Protocol, runtime_checkable

import torch

from enhance_dream.device import resolve_device

SUPPORTED_AUDIO_BACKENDS = ("wavtokenizer", "s3_sense", "longcat_semantic")
DEFAULT_AUDIO_BACKEND = "wavtokenizer"
WAVTOKENIZER_TOKEN_RATE = 75.0
S3_SENSE_TOKEN_RATE = 50.0
S3_SENSE_CODEBOOK_SIZE = 4096
LONGCAT_SEMANTIC_TOKEN_RATE = 1000.0 / 60.0
LONGCAT_SEMANTIC_CODEBOOK_SIZE = 8192


@runtime_checkable
class TargetTokenizer(Protocol):
    """Encodes waveform to discrete audio codes for training targets."""

    backend_name: str
    sample_rate: int
    codebook_size: int
    token_rate: float
    device: torch.device

    def encode_wav(self, wav: torch.Tensor) -> torch.LongTensor:
        """Encode mono waveform ``[B, T]`` (or ``[T]``) to codes ``[B, L]``."""

    def encode_wav_with_lengths(
        self,
        wav: torch.Tensor,
        *,
        sample_rate: int | None = None,
        valid_lengths: torch.LongTensor | None = None,
    ) -> tuple[torch.LongTensor, torch.LongTensor]:
        """Encode to ``codes [B, L]`` and ``code_lengths [B]`` (padding excluded)."""


def wav_lengths_to_code_lengths(
    valid_lengths: torch.Tensor,
    *,
    sample_rate: int,
    token_rate: float,
    max_length: int | None = None,
) -> torch.LongTensor:
    """Map waveform sample counts to codec token counts via ceil(hop) division."""
    hop = max(1, int(round(float(sample_rate) / float(token_rate))))
    code_lengths = (valid_lengths.long() + hop - 1) // hop
    code_lengths = torch.clamp(code_lengths, min=1)
    if max_length is not None:
        code_lengths = torch.clamp(code_lengths, max=int(max_length))
    return code_lengths.long()

@runtime_checkable
class WaveformDecoder(Protocol):
    """Decodes discrete codes (plus optional condition audio) to waveform."""

    backend_name: str
    sample_rate: int
    device: torch.device

    def decode_to_wav(
        self,
        codes: torch.LongTensor,
        *,
        condition_wav: torch.Tensor | None = None,
        condition_sample_rate: int | None = None,
        valid_lengths: torch.Tensor | None = None,
        code_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode codes to waveform ``[B, T]``.

        Symmetric codecs (WavTokenizer) ignore ``condition_wav``.
        Conditional decoders (SenSE CFM) require noisy condition audio.
        ``valid_lengths`` / ``code_lengths`` ignore right-padding in a mixed batch.
        """


@dataclass
class AudioBackend:
    """Bundled tokenizer/decoder pair chosen by ``audio_backend`` config."""

    name: str
    tokenizer: TargetTokenizer
    decoder: WaveformDecoder
    codebook_size: int
    token_rate: float
    # Gradual migration: existing train/infer code still expects WavTokenizerCodec.
    legacy_codec: Any | None = None

    def metadata(self) -> dict[str, Any]:
        return {
            "audio_backend": self.name,
            "tokenizer_type": getattr(self.tokenizer, "backend_name", self.name),
            "decoder_type": getattr(self.decoder, "backend_name", self.name),
            "token_rate": float(self.token_rate),
            "codebook_size": int(self.codebook_size),
            "tokenizer_sample_rate": int(self.tokenizer.sample_rate),
            "output_sample_rate": int(self.decoder.sample_rate),
        }


class WavTokenizerTargetAdapter:
    """TargetTokenizer view over an existing ``WavTokenizerCodec``."""

    backend_name = "wavtokenizer"

    def __init__(
        self,
        codec: Any,
        *,
        codebook_size: int = 4096,
        token_rate: float = WAVTOKENIZER_TOKEN_RATE,
    ):
        self._codec = codec
        self.sample_rate = int(codec.sample_rate)
        self.codebook_size = int(codebook_size)
        self.token_rate = float(token_rate)
        self.device = codec.device

    def encode_wav(self, wav: torch.Tensor) -> torch.LongTensor:
        return self._codec.encode_wav(wav)

    def encode_wav_with_lengths(
        self,
        wav: torch.Tensor,
        *,
        sample_rate: int | None = None,
        valid_lengths: torch.LongTensor | None = None,
    ) -> tuple[torch.LongTensor, torch.LongTensor]:
        del sample_rate  # WavTokenizer expects audio already at self.sample_rate
        codes = self.encode_wav(wav)
        batch_size, max_len = codes.shape
        if valid_lengths is None:
            code_lengths = torch.full(
                (batch_size,),
                max_len,
                dtype=torch.long,
                device=codes.device,
            )
        else:
            code_lengths = wav_lengths_to_code_lengths(
                valid_lengths.to(device=codes.device),
                sample_rate=self.sample_rate,
                token_rate=self.token_rate,
                max_length=max_len,
            )
        return codes, code_lengths

class WavTokenizerDecoderAdapter:
    """WaveformDecoder view over an existing ``WavTokenizerCodec``."""

    backend_name = "wavtokenizer"

    def __init__(self, codec: Any):
        self._codec = codec
        self.sample_rate = int(codec.sample_rate)
        self.device = codec.device

    def decode_to_wav(
        self,
        codes: torch.LongTensor,
        *,
        condition_wav: torch.Tensor | None = None,
        condition_sample_rate: int | None = None,
        valid_lengths: torch.Tensor | None = None,
        code_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del condition_wav, condition_sample_rate, valid_lengths
        if codes.ndim == 1:
            codes = codes.unsqueeze(0)
        return _decode_codes_respecting_lengths(self._codec, codes, code_lengths=code_lengths)


def _as_bt_waveform(wav: torch.Tensor) -> torch.Tensor:
    if wav.ndim == 1:
        return wav.unsqueeze(0)
    if wav.ndim == 2:
        return wav
    if wav.ndim == 3:
        if wav.shape[1] == 1:
            return wav[:, 0, :]
        return wav.mean(dim=1)
    raise ValueError(f"Expected waveform [T], [B, T], or [B, 1, T]; got {tuple(wav.shape)}")


def _pad_bt_waveforms(rows: list[torch.Tensor]) -> torch.Tensor:
    batch = [_as_bt_waveform(row) for row in rows]
    width = max(int(row.shape[-1]) for row in batch)
    out = batch[0].new_zeros(len(batch), width)
    for i, row in enumerate(batch):
        out[i, : row.shape[-1]] = row[0, : row.shape[-1]]
    return out


def _decode_codes_respecting_lengths(
    codec: Any,
    codes: torch.LongTensor,
    *,
    code_lengths: torch.Tensor | None,
) -> torch.Tensor:
    """Decode valid code spans so padded codebook-0 frames cannot leak into tails."""
    if code_lengths is None:
        return _as_bt_waveform(codec.decode_codes(codes))

    lengths = code_lengths.to(device=codes.device, dtype=torch.long).reshape(codes.shape[0])
    lengths = torch.clamp(lengths, min=1, max=codes.shape[1])
    if int(lengths.min()) == int(lengths.max()):
        n = int(lengths[0])
        return _as_bt_waveform(codec.decode_codes(codes[:, :n]))

    rows = [
        _as_bt_waveform(codec.decode_codes(codes[i : i + 1, : int(n)]))
        for i, n in enumerate(lengths.tolist())
    ]
    return _pad_bt_waveforms(rows)


def _require_attr(args: Any, name: str) -> Any:
    value = getattr(args, name, None)
    if value is None or value == "":
        raise ValueError(f"audio backend requires args.{name}")
    return value


def build_wavtokenizer_backend(args: Any) -> AudioBackend:
    from enhance_dream.wavtokenizer_codec import WavTokenizerCodec

    device = resolve_device(getattr(args, "device", None) or "auto")
    codec = WavTokenizerCodec(
        config_path=str(_require_attr(args, "wavtokenizer_config")),
        ckpt_path=str(_require_attr(args, "wavtokenizer_ckpt")),
        device=device,
        sample_rate=int(getattr(args, "codec_sample_rate", 24000)),
        bandwidth_id=int(getattr(args, "wavtokenizer_bandwidth_id", 0)),
    )
    codebook_size = int(getattr(args, "audio_codebook_size", 4096))
    token_rate = float(getattr(args, "audio_token_rate", WAVTOKENIZER_TOKEN_RATE))
    tokenizer = WavTokenizerTargetAdapter(
        codec,
        codebook_size=codebook_size,
        token_rate=token_rate,
    )
    decoder = WavTokenizerDecoderAdapter(codec)
    return AudioBackend(
        name="wavtokenizer",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=codebook_size,
        token_rate=token_rate,
        legacy_codec=codec,
    )


class UnloadedWaveformDecoder:
    """Placeholder decoder for train-only backends that skip CFM/vocoder load."""

    def __init__(self, *, backend_name: str, sample_rate: int, device: torch.device | str):
        self.backend_name = backend_name
        self.sample_rate = int(sample_rate)
        self.device = torch.device(device)

    def decode_to_wav(
        self,
        codes: torch.LongTensor,
        *,
        condition_wav: torch.Tensor | None = None,
        condition_sample_rate: int | None = None,
        valid_lengths: torch.Tensor | None = None,
        code_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del codes, condition_wav, condition_sample_rate, valid_lengths, code_lengths
        raise RuntimeError(
            f"Waveform decoder for backend={self.backend_name!r} was not loaded. "
            "Rebuild with sense_load_decoder=True (inference) to decode audio."
        )


def audio_backend_identity(
    args: Any,
    *,
    backend: AudioBackend | None = None,
) -> dict[str, Any]:
    """Stable identity used in config.json / checkpoints for cross-backend guards."""
    if backend is not None:
        meta = backend.metadata()
        return {
            "audio_backend": meta["audio_backend"],
            "tokenizer_type": meta["tokenizer_type"],
            "decoder_type": meta["decoder_type"],
            "token_rate": float(meta["token_rate"]),
            "codebook_size": int(meta["codebook_size"]),
        }
    name = str(getattr(args, "audio_backend", DEFAULT_AUDIO_BACKEND) or DEFAULT_AUDIO_BACKEND)
    name = name.strip().lower()
    if name == "s3_sense":
        token_rate = float(getattr(args, "audio_token_rate", S3_SENSE_TOKEN_RATE))
        codebook_size = int(getattr(args, "audio_codebook_size", S3_SENSE_CODEBOOK_SIZE))
        tokenizer_type = "s3_sense"
        decoder_type = "s3_sense"
    elif name == "longcat_semantic":
        token_rate = float(getattr(args, "audio_token_rate", LONGCAT_SEMANTIC_TOKEN_RATE))
        codebook_size = int(getattr(args, "audio_codebook_size", LONGCAT_SEMANTIC_CODEBOOK_SIZE))
        tokenizer_type = "longcat_semantic"
        decoder_type = "longcat_semantic"
    else:
        token_rate = float(getattr(args, "audio_token_rate", WAVTOKENIZER_TOKEN_RATE))
        codebook_size = int(getattr(args, "audio_codebook_size", 4096))
        tokenizer_type = "wavtokenizer"
        decoder_type = "wavtokenizer"
    return {
        "audio_backend": name,
        "tokenizer_type": tokenizer_type,
        "decoder_type": decoder_type,
        "token_rate": token_rate,
        "codebook_size": codebook_size,
    }


def _identity_from_mapping(mapping: Any) -> dict[str, Any]:
    if mapping is None:
        mapping = {}
    if not isinstance(mapping, dict):
        mapping = vars(mapping)
    # Older WavTokenizer checkpoints omit audio_backend → treat as wavtokenizer.
    name = str(mapping.get("audio_backend") or DEFAULT_AUDIO_BACKEND).strip().lower()
    if "token_rate" in mapping and mapping["token_rate"] is not None:
        token_rate = float(mapping["token_rate"])
    elif mapping.get("audio_token_rate") is not None:
        token_rate = float(mapping["audio_token_rate"])
    else:
        if name == "s3_sense":
            token_rate = S3_SENSE_TOKEN_RATE
        elif name == "longcat_semantic":
            token_rate = LONGCAT_SEMANTIC_TOKEN_RATE
        else:
            token_rate = WAVTOKENIZER_TOKEN_RATE
    default_codebook = LONGCAT_SEMANTIC_CODEBOOK_SIZE if name == "longcat_semantic" else 4096
    codebook_size = int(mapping.get("codebook_size") or mapping.get("audio_codebook_size") or default_codebook)
    tokenizer_type = str(mapping.get("tokenizer_type") or name)
    decoder_type = str(mapping.get("decoder_type") or name)
    return {
        "audio_backend": name,
        "tokenizer_type": tokenizer_type,
        "decoder_type": decoder_type,
        "token_rate": token_rate,
        "codebook_size": codebook_size,
    }


def assert_compatible_audio_backend(
    checkpoint_args: Any,
    current_args: Any,
    *,
    context: str = "resume",
) -> None:
    """Hard-fail when checkpoint and current run disagree on audio target identity."""
    left = _identity_from_mapping(checkpoint_args)
    right = _identity_from_mapping(current_args)
    # Train may unload CFM decoder; ignore decoder_type for resume compatibility.
    keys = ("audio_backend", "tokenizer_type", "token_rate", "codebook_size")
    mismatches = []
    for key in keys:
        if key == "token_rate":
            # Configs may spell LongCat's 60 ms hop as 16.6666667 while the
            # implementation derives it as 1000/60.  Treat this serialization
            # round-off as equivalent; backend type and codebook remain exact.
            if not math.isclose(float(left[key]), float(right[key]), rel_tol=1e-7, abs_tol=1e-7):
                mismatches.append(key)
        elif left[key] != right[key]:
            mismatches.append(key)
    if not mismatches:
        return
    details = ", ".join(f"{k}: ckpt={left[k]!r} current={right[k]!r}" for k in mismatches)
    raise ValueError(
        f"Incompatible audio backend for {context}: {details}. "
        "WavTokenizer and s3_sense checkpoints are not interchangeable."
    )


def build_s3_tokenizer_target(args: Any):
    """Build the S3 v1 target encoder."""
    from enhance_dream.s3tokenizer_target import (
        DEFAULT_S3_DOWNLOAD_ROOT,
        DEFAULT_S3_MODEL_NAME,
        S3TokenizerTarget,
    )

    device = resolve_device(getattr(args, "device", None) or "auto")
    download_root = getattr(args, "s3tokenizer_download_root", None) or DEFAULT_S3_DOWNLOAD_ROOT
    model_name = getattr(args, "s3tokenizer_model_name", None) or DEFAULT_S3_MODEL_NAME
    codebook_size = int(getattr(args, "audio_codebook_size", S3_SENSE_CODEBOOK_SIZE))
    token_rate = float(getattr(args, "audio_token_rate", S3_SENSE_TOKEN_RATE))
    sample_rate = int(getattr(args, "sample_rate", 24000))
    return S3TokenizerTarget(
        model_name=str(model_name),
        download_root=download_root,
        device=device,
        sample_rate=sample_rate,
        codebook_size=codebook_size,
        token_rate=token_rate,
    )


def build_longcat_semantic_target(args: Any):
    """Build the frozen LongCat semantic encoder used for Dream labels."""
    from enhance_dream.longcat_semantic_target import (
        DEFAULT_LONGCAT_ROOT,
        LONGCAT_CODEBOOK_SIZE,
        LONGCAT_SAMPLE_RATE,
        LONGCAT_TOKEN_RATE,
        LongCatSemanticTarget,
    )

    device = resolve_device(getattr(args, "device", None) or "auto")
    codebook_size = int(getattr(args, "audio_codebook_size", LONGCAT_CODEBOOK_SIZE))
    token_rate = float(getattr(args, "audio_token_rate", LONGCAT_TOKEN_RATE))
    if codebook_size != LONGCAT_CODEBOOK_SIZE:
        raise ValueError(
            f"longcat_semantic requires audio_codebook_size={LONGCAT_CODEBOOK_SIZE}, got {codebook_size}"
        )
    root = getattr(args, "longcat_root", None) or DEFAULT_LONGCAT_ROOT
    return LongCatSemanticTarget(
        root=root,
        encoder_config=getattr(args, "longcat_encoder_config", None),
        encoder_ckpt=getattr(args, "longcat_encoder_ckpt", None),
        device=device,
    )


def build_sense_flow_decoder(args: Any):
    """Build frozen SenSE CFM + BigVGAN decoder."""
    from enhance_dream.sense_flow_decoder import (
        DEFAULT_FM_CKPT,
        DEFAULT_FM_CONFIG,
        DEFAULT_SENSE_ROOT,
        DEFAULT_VOCODER_DIR,
        SenseFlowDecoder,
    )

    device = resolve_device(getattr(args, "device", None) or "auto")
    return SenseFlowDecoder(
        sense_root=getattr(args, "sense_root", None) or DEFAULT_SENSE_ROOT,
        fm_config_path=getattr(args, "sense_fm_config", None) or DEFAULT_FM_CONFIG,
        fm_ckpt_path=getattr(args, "sense_fm_ckpt", None) or DEFAULT_FM_CKPT,
        vocoder_path=getattr(args, "sense_vocoder_path", None) or DEFAULT_VOCODER_DIR,
        device=device,
        sample_rate=int(getattr(args, "sense_output_sample_rate", 24000)),
        nfe_step=int(getattr(args, "sense_nfe_step", 8)),
        cfg_strength=float(getattr(args, "sense_cfg_strength", 0.5)),
        cfg_null_mode=str(getattr(args, "sense_cfg_null_mode", "token_and_noisy")),
        sway_sampling_coef=float(getattr(args, "sense_sway_sampling_coef", -1.0)),
        seed=getattr(args, "sense_seed", 0),
        match_rms=bool(getattr(args, "sense_match_rms", True)),
        fm_variant=str(getattr(args, "sense_fm_variant", "standard")),
    )


def build_s3_sense_backend(args: Any) -> AudioBackend:
    tokenizer = build_s3_tokenizer_target(args)
    codebook_size = int(getattr(args, "audio_codebook_size", S3_SENSE_CODEBOOK_SIZE))
    token_rate = float(getattr(args, "audio_token_rate", S3_SENSE_TOKEN_RATE))
    # Training only needs target encode; skip heavy CFM/BigVGAN unless requested.
    load_decoder = bool(getattr(args, "sense_load_decoder", True))
    if load_decoder:
        decoder: WaveformDecoder = build_sense_flow_decoder(args)
    else:
        decoder = UnloadedWaveformDecoder(
            backend_name="s3_sense",
            sample_rate=int(getattr(args, "sense_output_sample_rate", 24000)),
            device=getattr(tokenizer, "device", "cpu"),
        )
    return AudioBackend(
        name="s3_sense",
        tokenizer=tokenizer,
        decoder=decoder,
        codebook_size=codebook_size,
        token_rate=token_rate,
        # Training code historically expected a codec-like encode_wav object.
        legacy_codec=tokenizer,
    )


def build_audio_backend(args: Any) -> AudioBackend:
    """Construct the configured audio backend."""
    name = str(getattr(args, "audio_backend", DEFAULT_AUDIO_BACKEND) or DEFAULT_AUDIO_BACKEND)
    name = name.strip().lower()
    if name == "wavtokenizer":
        return build_wavtokenizer_backend(args)
    if name == "s3_sense":
        return build_s3_sense_backend(args)
    if name == "longcat_semantic":
        tokenizer = build_longcat_semantic_target(args)
        return AudioBackend(
            name="longcat_semantic",
            tokenizer=tokenizer,
            decoder=UnloadedWaveformDecoder(
                backend_name="longcat_semantic",
                sample_rate=int(getattr(args, "sense_output_sample_rate", 24000)),
                device=tokenizer.device,
            ),
            codebook_size=LONGCAT_SEMANTIC_CODEBOOK_SIZE,
            token_rate=LONGCAT_SEMANTIC_TOKEN_RATE,
            legacy_codec=tokenizer,
        )
    supported = ", ".join(SUPPORTED_AUDIO_BACKENDS)
    raise ValueError(f"Unknown audio_backend={name!r}. Supported: {supported}")
