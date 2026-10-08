"""Native AR inference: condition encode → cached NTP generate → waveform decode."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from enhance_ar.config import build_native_audio_ar
from enhance_dream.device import resolve_device, set_device
from enhance_ar.model import NativeAudioAR
from enhance_dream.audio_backend import (
    AudioBackend,
    assert_compatible_audio_backend,
    audio_backend_identity,
    build_audio_backend,
    wav_lengths_to_code_lengths,
)
from enhance_dream.inference import (
    _fit_restored_length,
    _pad_mono_waveforms,
    _resample_mono_batch,
    _resample_waveform,
    _scale_sample_count,
    _scale_sample_lengths,
    _stitch_chunks_with_crossfade,
    _to_mono_1d,
    _to_mono_batch,
    _varlen_chunk_starts,
    resolve_audio_backend,
    uses_native_varlen_restore,
)
from online_degrade_pairs.audio_file_dataset import (
    DEFAULT_AUDIO_EXTS,
    convert_channels,
    load_audio,
    scan_audio_files,
)
import train as dream_train


def expected_token_cap(
    num_samples: int,
    *,
    sample_rate: int,
    token_rate: float,
    slack: float = 1.2,
) -> int:
    expected = max(1, int(math.ceil(float(num_samples) / float(sample_rate) * float(token_rate))))
    return max(8, int(math.ceil(expected * float(slack))) + 8)


@torch.no_grad()
def restore_codes_ar(
    model: NativeAudioAR,
    condition_embeds: torch.Tensor,
    *,
    condition_mask: torch.Tensor | None = None,
    max_new_tokens: int,
    temperature: float = 0.0,
    max_audio_tokens: int | None = None,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    return model.generate_codes(
        condition_embeds,
        condition_mask=condition_mask,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        max_audio_tokens=max_audio_tokens,
    )


def generated_code_lengths(pred_codes: torch.Tensor) -> torch.LongTensor:
    """Valid length of left-aligned 0-padded AR codes (trailing zeros dropped)."""
    if pred_codes.ndim != 2:
        raise ValueError(f"Expected pred_codes [B, L], got {tuple(pred_codes.shape)}")
    if pred_codes.shape[1] == 0:
        return torch.ones(pred_codes.shape[0], dtype=torch.long, device=pred_codes.device)
    # Keep interior zeros (valid audio id 0) by scanning from the last non-zero.
    nonempty = pred_codes.ne(0)
    from_end = nonempty.flip(1).long().cumsum(dim=1).flip(1).gt(0)
    lengths = from_end.long().sum(dim=1)
    return torch.clamp(lengths, min=1)


@torch.no_grad()
def restore_waveform_chunks(
    wav_batch: torch.Tensor,
    *,
    model: NativeAudioAR,
    source_sample_rate: int,
    audio_backend: AudioBackend | None = None,
    codec: Any | None = None,
    temperature: float = 0.0,
    token_length_slack: float = 1.2,
    cfm_condition_wav: torch.Tensor | None = None,
    cfm_condition_sample_rate: int | None = None,
    valid_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    backend = resolve_audio_backend(audio_backend=audio_backend, codec=codec)
    decoder = backend.decoder
    output_sr = int(decoder.sample_rate)

    model.eval()
    wav_batch = _to_mono_batch(wav_batch).to(device=model.device, dtype=torch.float32)
    if wav_batch.dim() != 2:
        raise ValueError(f"Expected wav_batch [B, T], got {tuple(wav_batch.shape)}")

    token_valid = None
    if valid_lengths is not None:
        token_valid = valid_lengths.to(device=wav_batch.device, dtype=torch.long).view(wav_batch.shape[0])
        token_valid = torch.clamp(token_valid, min=1, max=wav_batch.shape[-1])

    hint_lengths = token_valid if token_valid is not None else torch.full(
        (wav_batch.shape[0],), wav_batch.shape[-1], dtype=torch.long, device=wav_batch.device
    )
    code_hints = wav_lengths_to_code_lengths(
        hint_lengths,
        sample_rate=source_sample_rate,
        token_rate=float(backend.token_rate),
    )
    L_hint = int(code_hints.max().item())
    encode_masked = getattr(model, "_encode_condition_with_mask")
    condition_embeds, condition_mask = encode_masked(
        wav_batch,
        sample_rate=source_sample_rate,
        target_len=max(1, L_hint),
        valid_lengths=token_valid,
        code_lengths=code_hints if token_valid is not None else None,
    )
    sample_caps = [
        expected_token_cap(
            int(hint_lengths[index]),
            sample_rate=source_sample_rate,
            token_rate=float(backend.token_rate),
            slack=token_length_slack,
        )
        for index in range(wav_batch.shape[0])
    ]
    max_new_tokens = max(sample_caps)
    pred_codes, code_lengths = restore_codes_ar(
        model,
        condition_embeds,
        condition_mask=condition_mask,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        max_audio_tokens=max_new_tokens,
    )
    if pred_codes.shape[1] == 0:
        pred_codes = torch.zeros((wav_batch.shape[0], 1), dtype=torch.long, device=model.device)
        code_lengths = torch.ones(wav_batch.shape[0], dtype=torch.long, device=model.device)
    code_lengths = torch.clamp(code_lengths.to(device=pred_codes.device, dtype=torch.long), min=1)
    L = int(pred_codes.shape[1])
    pad_codes = torch.arange(L, device=pred_codes.device).unsqueeze(0) >= code_lengths.unsqueeze(1)
    pred_codes = pred_codes.masked_fill(pad_codes, 0)

    if cfm_condition_wav is not None:
        cond_sr = int(cfm_condition_sample_rate if cfm_condition_sample_rate is not None else source_sample_rate)
        cond_batch = _to_mono_batch(cfm_condition_wav).to(device=model.device, dtype=torch.float32)
        decode_cond = _resample_mono_batch(cond_batch, cond_sr, output_sr, device=model.device)
    else:
        decode_cond = _resample_mono_batch(wav_batch, source_sample_rate, output_sr, device=model.device)
    target_cfm_len = _scale_sample_count(
        int(wav_batch.shape[-1]),
        source_sample_rate=source_sample_rate,
        target_sample_rate=output_sr,
    )
    if decode_cond.shape[-1] != target_cfm_len:
        fitted = [_fit_restored_length(decode_cond[i], target_cfm_len) for i in range(decode_cond.shape[0])]
        decode_cond = torch.stack(fitted, dim=0)

    cfm_valid = None
    if token_valid is not None:
        cfm_valid = _scale_sample_lengths(
            token_valid,
            source_sample_rate=source_sample_rate,
            target_sample_rate=output_sr,
            max_samples=decode_cond.shape[-1],
        )
    enhanced = decoder.decode_to_wav(
        pred_codes,
        condition_wav=decode_cond,
        condition_sample_rate=output_sr,
        valid_lengths=cfm_valid,
        code_lengths=code_lengths,
    )
    if enhanced.dim() == 1:
        enhanced = enhanced.unsqueeze(0)
    elif enhanced.dim() == 3:
        enhanced = enhanced.mean(dim=1)
    target_len = int(round(wav_batch.shape[-1] * float(output_sr) / float(source_sample_rate)))
    if enhanced.shape[-1] != target_len:
        fitted = [_fit_restored_length(enhanced[i], target_len) for i in range(enhanced.shape[0])]
        enhanced = torch.stack(fitted, dim=0)
    return enhanced.detach().cpu().float(), L


@torch.no_grad()
def restore_waveforms_varlen(
    wavs: list[torch.Tensor],
    *,
    model: NativeAudioAR,
    source_sample_rate: int,
    audio_backend: AudioBackend | None = None,
    codec: Any | None = None,
    cfm_wavs: list[torch.Tensor] | None = None,
    temperature: float = 0.0,
    token_length_slack: float = 1.2,
) -> tuple[list[torch.Tensor], dict]:
    backend = resolve_audio_backend(audio_backend=audio_backend, codec=codec)
    output_sr = int(backend.decoder.sample_rate)
    wav_batch, lengths = _pad_mono_waveforms([_to_mono_1d(w).to(dtype=torch.float32) for w in wavs])
    cfm_batch = None
    if cfm_wavs is not None:
        aligned = []
        for index in range(len(wavs)):
            target = _scale_sample_count(
                int(lengths[index]),
                source_sample_rate=source_sample_rate,
                target_sample_rate=output_sr,
            )
            aligned.append(_fit_restored_length(_to_mono_1d(cfm_wavs[index]).to(dtype=torch.float32), target))
        cfm_batch, _ = _pad_mono_waveforms(aligned)
    restored, num_tokens = restore_waveform_chunks(
        wav_batch,
        model=model,
        source_sample_rate=source_sample_rate,
        audio_backend=backend,
        temperature=temperature,
        token_length_slack=token_length_slack,
        cfm_condition_wav=cfm_batch,
        cfm_condition_sample_rate=None if cfm_batch is None else output_sr,
        valid_lengths=lengths,
    )
    out_lengths = _scale_sample_lengths(
        lengths,
        source_sample_rate=source_sample_rate,
        target_sample_rate=output_sr,
        max_samples=restored.shape[-1],
    )
    parts = [_fit_restored_length(restored[i], int(out_lengths[i])) for i in range(len(wavs))]
    info = {
        "restore_mode": "variable_length",
        "chunk_seconds": None,
        "overlap_seconds": 0.0,
        "hop_seconds": None,
        "chunk_batch_size": len(wavs),
        "num_chunks": 1,
        "num_tokens": int(num_tokens),
        "input_samples": int(lengths.sum()),
        "audio_backend": backend.name,
        "token_rate": float(backend.token_rate),
        "generation_mode": "autoregressive",
    }
    return parts, info


@torch.no_grad()
def restore_waveform_chunked(
    wav_source: torch.Tensor,
    *,
    model: NativeAudioAR,
    source_sample_rate: int,
    audio_backend: AudioBackend | None = None,
    codec: Any | None = None,
    chunk_seconds: float = 10.0,
    overlap_seconds: float = 1.0,
    temperature: float = 0.0,
    token_length_slack: float = 1.2,
    cfm_condition_wav: torch.Tensor | None = None,
    cfm_condition_sample_rate: int | None = None,
) -> tuple[torch.Tensor, dict]:
    backend = resolve_audio_backend(audio_backend=audio_backend, codec=codec)
    output_sr = int(backend.decoder.sample_rate)
    wav_source = _to_mono_1d(wav_source).to(dtype=torch.float32)
    chunk_samples = int(round(source_sample_rate * float(chunk_seconds)))
    overlap_samples = int(round(source_sample_rate * float(overlap_seconds)))
    hop_samples = chunk_samples - overlap_samples
    if chunk_samples <= 0 or hop_samples <= 0:
        raise ValueError(f"Invalid chunk/hop samples: chunk={chunk_samples}, hop={hop_samples}")
    total = int(wav_source.numel())
    starts = _varlen_chunk_starts(total, chunk_samples, hop_samples)
    restored_parts: list[torch.Tensor] = []
    token_counts: list[int] = []
    valid_lengths: list[int] = []
    for start in starts:
        end = min(start + chunk_samples, total)
        valid = end - start
        valid_lengths.append(valid)
        chunk = wav_source[start:end]
        cond_chunk = None
        cond_sr = None
        if cfm_condition_wav is not None:
            cond_sr = int(cfm_condition_sample_rate if cfm_condition_sample_rate is not None else output_sr)
            c_start = _scale_sample_count(start, source_sample_rate=source_sample_rate, target_sample_rate=cond_sr)
            c_valid = _scale_sample_count(valid, source_sample_rate=source_sample_rate, target_sample_rate=cond_sr)
            cond_src = _to_mono_1d(cfm_condition_wav).to(dtype=torch.float32)
            cond_chunk = cond_src[c_start : c_start + c_valid]
        restored, num_tokens = restore_waveform_chunks(
            chunk.unsqueeze(0),
            model=model,
            source_sample_rate=source_sample_rate,
            audio_backend=backend,
            temperature=temperature,
            token_length_slack=token_length_slack,
            cfm_condition_wav=None if cond_chunk is None else cond_chunk.unsqueeze(0),
            cfm_condition_sample_rate=cond_sr,
            valid_lengths=torch.tensor([valid], dtype=torch.long),
        )
        out_valid = max(1, int(round(valid * float(output_sr) / float(source_sample_rate))))
        restored_parts.append(_fit_restored_length(restored[0], out_valid))
        token_counts.append(int(num_tokens))
    output_starts = [int(round(start * float(output_sr) / float(source_sample_rate))) for start in starts]
    output_total = int(round(total * float(output_sr) / float(source_sample_rate)))
    wav_out = _stitch_chunks_with_crossfade(restored_parts, output_starts, output_total)
    info = {
        "chunk_seconds": float(chunk_seconds),
        "overlap_seconds": float(overlap_seconds),
        "hop_seconds": float(hop_samples) / float(source_sample_rate),
        "chunk_batch_size": 1,
        "num_chunks": len(starts),
        "input_samples": total,
        "output_sample_rate": output_sr,
        "num_tokens": int(sum(token_counts)),
        "audio_backend": backend.name,
        "token_rate": float(backend.token_rate),
        "generation_mode": "autoregressive",
        "restore_mode": "variable_length_chunked",
    }
    return wav_out, info


@torch.no_grad()
def enhance_one_file(
    degraded_path: str,
    output_path: str,
    *,
    model: NativeAudioAR,
    audio_backend: AudioBackend,
    source_sample_rate: int = 16000,
    chunk_seconds: float = 10.0,
    overlap_seconds: float = 1.0,
    temperature: float = 0.0,
    token_length_slack: float = 1.2,
    cfm_condition_path: str | None = None,
    variable_length: bool = True,
) -> dict:
    model.eval()
    wav_native, in_sr = load_audio(degraded_path)
    wav_native = convert_channels(wav_native, 1)
    wav_native = _to_mono_1d(wav_native).cpu()
    wav_source = _to_mono_1d(_resample_waveform(wav_native, in_sr, source_sample_rate)).cpu()
    decoder_sr = int(audio_backend.decoder.sample_rate)
    if cfm_condition_path:
        cond_src, cond_sr = load_audio(cfm_condition_path)
        cond_src = convert_channels(cond_src, 1)
        cfm_wav = _to_mono_1d(_resample_waveform(cond_src, cond_sr, decoder_sr)).cpu()
    else:
        cfm_wav = _to_mono_1d(_resample_waveform(wav_native, in_sr, decoder_sr)).cpu()

    native_varlen = uses_native_varlen_restore(
        int(wav_source.numel()),
        sample_rate=source_sample_rate,
        max_seconds=chunk_seconds,
        variable_length=variable_length,
    )
    if native_varlen:
        parts, chunk_info = restore_waveforms_varlen(
            [wav_source],
            model=model,
            source_sample_rate=source_sample_rate,
            audio_backend=audio_backend,
            cfm_wavs=[cfm_wav],
            temperature=temperature,
            token_length_slack=token_length_slack,
        )
        wav_out = parts[0]
        restore_mode = "variable_length"
    else:
        wav_out, chunk_info = restore_waveform_chunked(
            wav_source,
            model=model,
            source_sample_rate=source_sample_rate,
            audio_backend=audio_backend,
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
            temperature=temperature,
            token_length_slack=token_length_slack,
            cfm_condition_wav=cfm_wav,
            cfm_condition_sample_rate=decoder_sr,
        )
        restore_mode = "variable_length_chunked"
    wav_np = wav_out.numpy()
    out_sr = int(audio_backend.decoder.sample_rate)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, wav_np, out_sr, subtype="PCM_16")
    return {
        "input_path": degraded_path,
        "output_path": output_path,
        "num_tokens": chunk_info["num_tokens"],
        "num_chunks": chunk_info["num_chunks"],
        "chunk_seconds": chunk_info.get("chunk_seconds"),
        "overlap_seconds": chunk_info.get("overlap_seconds"),
        "hop_seconds": chunk_info.get("hop_seconds"),
        "input_samples": chunk_info["input_samples"],
        "output_samples": int(wav_np.shape[-1]),
        "output_sample_rate": out_sr,
        "audio_backend": audio_backend.name,
        "token_rate": float(audio_backend.token_rate),
        "temperature": float(temperature),
        "generation_mode": "autoregressive",
        "restore_mode": restore_mode,
        "cfm_condition_path": cfm_condition_path,
        "cfm_condition_override": bool(cfm_condition_path),
    }


_PATH_KEYS = (
    "wavtokenizer_config",
    "wavtokenizer_ckpt",
    "dream_path",
    "wavlm_path",
    "whisper_path",
    "s3tokenizer_download_root",
    "sense_root",
    "sense_fm_config",
    "sense_fm_ckpt",
    "sense_vocoder_path",
)
_LEGACY_RUN_CONFIG_DEFAULTS: dict[str, Any] = {
    "wavlm_layer_weighting": False,
    "wavlm_layer_weighting_init": "uniform",
    "whisper_path": None,
    "whisper_sample_rate": 16000,
    "whisper_layer_weighting": False,
    "whisper_layer_weighting_init": "uniform",
    "ar_hidden_size": 768,
    "ar_num_layers": 19,
    "ar_num_attention_heads": 12,
    "ar_num_key_value_heads": 4,
    "ar_intermediate_size": 3008,
    "ar_rope_theta": 1_000_000.0,
    "ar_attention_dropout": 0.0,
    "ar_max_position_embeddings": 4096,
    "token_length_slack": 1.2,
}


def _namespace_from_run_config(config_path: Path) -> argparse.Namespace:
    with config_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = json.load(handle)
    return argparse.Namespace(**raw)


def _resolve_repo_path(path_like: str | Path) -> str:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return str(path)
    candidate = (PROJECT_ROOT / path).resolve()
    if candidate.exists():
        return str(candidate)
    return str(path)


def prepare_model(
    args_ns: argparse.Namespace,
    checkpoint_path: Path,
    device: torch.device,
    *,
    sense_nfe_step: int | None = None,
    sense_cfg_strength: float | None = None,
    sense_cfg_null_mode: str | None = None,
    sense_seed: int | None = None,
):
    for key, default in _LEGACY_RUN_CONFIG_DEFAULTS.items():
        if not hasattr(args_ns, key):
            setattr(args_ns, key, default)
    for key in _PATH_KEYS:
        value = getattr(args_ns, key, None)
        if value:
            setattr(args_ns, key, _resolve_repo_path(value))

    backend_name = str(getattr(args_ns, "audio_backend", "wavtokenizer") or "wavtokenizer").strip().lower()
    args_ns.device = str(device)
    if backend_name == "s3_sense":
        args_ns.sense_load_decoder = True
        if sense_nfe_step is not None:
            args_ns.sense_nfe_step = int(sense_nfe_step)
        if sense_cfg_strength is not None:
            args_ns.sense_cfg_strength = float(sense_cfg_strength)
        if sense_cfg_null_mode is not None:
            args_ns.sense_cfg_null_mode = str(sense_cfg_null_mode)
        if sense_seed is not None:
            args_ns.sense_seed = int(sense_seed)
        if getattr(args_ns, "audio_token_rate", None) is None:
            args_ns.audio_token_rate = 50.0
    elif getattr(args_ns, "audio_token_rate", None) is None:
        args_ns.audio_token_rate = 75.0

    audio_backend = build_audio_backend(args_ns)
    identity = audio_backend_identity(args_ns, backend=audio_backend)
    for key, value in identity.items():
        setattr(args_ns, key, value)

    model = build_native_audio_ar(args_ns).to(device)
    for param in model.parameters():
        param.requires_grad_(True)
    model.condition_encoder.freeze_feature_extractors()
    if getattr(args_ns, "trainable_param_dtype", "float32") == "float32":
        dream_train.cast_trainable_parameters(model, torch.float32)

    checkpoint, resolved_ckpt = dream_train.load_resume_checkpoint(checkpoint_path)
    ckpt_identity = checkpoint.get("audio_backend") or checkpoint.get("args") or vars(args_ns)
    assert_compatible_audio_backend(ckpt_identity, args_ns, context=f"infer from {resolved_ckpt}")
    dream_train.load_trainable_state(model, checkpoint["model_trainable"])
    model.eval()
    step = int(checkpoint.get("step", -1))
    return audio_backend, model, resolved_ckpt, step


def _parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Native AR batch restoration.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cfm-condition-dir", type=Path, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--token-length-slack", type=float, default=None)
    parser.add_argument("--chunk-seconds", type=float, default=None)
    parser.add_argument("--overlap-seconds", type=float, default=1.0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sense-fm-ckpt", type=Path, default=None)
    parser.add_argument("--sense-nfe-step", type=int, default=None)
    parser.add_argument("--sense-cfg-strength", type=float, default=None)
    parser.add_argument(
        "--sense-cfg-null-mode",
        choices=("token_and_noisy", "token_only"),
        default=None,
        help=(
            "SenSE CFG null branch: token_and_noisy (legacy) or token_only "
            "(keep noisy wav)."
        ),
    )
    parser.add_argument("--sense-seed", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def index_audio_by_stem(directory: Path) -> dict[str, Path]:
    files = scan_audio_files(directory, exts=DEFAULT_AUDIO_EXTS)
    index: dict[str, Path] = {}
    for path in files:
        if path.stem in index:
            raise ValueError(f"Duplicate stems in {directory}: {path.stem}")
        index[path.stem] = path
    return index


def main() -> None:
    cli = _parse_cli()
    run_dir = cli.run_dir.expanduser().resolve()
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing run config: {config_path}")
    checkpoint_path = (cli.checkpoint or (run_dir / "latest.pt")).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    args_ns = _namespace_from_run_config(config_path)
    if cli.sense_fm_ckpt is not None:
        args_ns.sense_fm_ckpt = str(cli.sense_fm_ckpt.expanduser().resolve())
    device = set_device(resolve_device(cli.device))
    seed = cli.seed if cli.seed is not None else int(getattr(args_ns, "seed", 42))
    dream_train.set_seed(seed)

    files = sorted(scan_audio_files(cli.input_dir.expanduser().resolve(), exts=DEFAULT_AUDIO_EXTS))
    if int(cli.num_shards) > 1:
        files = [path for index, path in enumerate(files) if index % int(cli.num_shards) == int(cli.shard_index)]
    if cli.limit and cli.limit > 0:
        files = files[: cli.limit]
    if not files:
        raise FileNotFoundError(f"No audio files found under {cli.input_dir}")

    audio_backend, model, resolved_ckpt, ckpt_step = prepare_model(
        args_ns,
        checkpoint_path,
        device,
        sense_nfe_step=cli.sense_nfe_step,
        sense_cfg_strength=cli.sense_cfg_strength,
        sense_cfg_null_mode=cli.sense_cfg_null_mode,
        sense_seed=cli.sense_seed,
    )
    source_sample_rate = int(args_ns.sample_rate)
    variable_length = bool(getattr(args_ns, "variable_length", True))
    chunk_seconds = float(cli.chunk_seconds if cli.chunk_seconds is not None else getattr(args_ns, "seconds", 10.0))
    slack = float(cli.token_length_slack if cli.token_length_slack is not None else getattr(args_ns, "token_length_slack", 1.2))

    cfm_index = None
    if cli.cfm_condition_dir is not None:
        cfm_index = index_audio_by_stem(cli.cfm_condition_dir.expanduser().resolve())

    output_dir = cli.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    meta = {
        "run_dir": str(run_dir),
        "checkpoint": str(resolved_ckpt),
        "checkpoint_step": ckpt_step,
        "input_dir": str(cli.input_dir),
        "output_dir": str(output_dir),
        "temperature": cli.temperature,
        "token_length_slack": slack,
        "chunk_seconds": chunk_seconds,
        "overlap_seconds": cli.overlap_seconds,
        "variable_length": variable_length,
        "generation_mode": "autoregressive",
        "model_arch": "native_audio_ar",
        "audio_backend": audio_backend.name,
        "source_sample_rate": source_sample_rate,
        "seed": seed,
        "device": str(device),
        "num_files": len(files),
    }
    with (output_dir / "inference_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)

    t0 = time.time()
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for path in files:
            rel = path.relative_to(cli.input_dir.expanduser().resolve())
            out_path = (output_dir / rel).with_suffix(".wav")
            if out_path.is_file() and cli.skip_existing and not cli.overwrite:
                continue
            cfm_path = None if cfm_index is None else str(cfm_index[path.stem])
            info = enhance_one_file(
                str(path),
                str(out_path),
                model=model,
                audio_backend=audio_backend,
                source_sample_rate=source_sample_rate,
                chunk_seconds=chunk_seconds,
                overlap_seconds=float(cli.overlap_seconds),
                temperature=float(cli.temperature),
                token_length_slack=slack,
                cfm_condition_path=cfm_path,
                variable_length=variable_length,
            )
            manifest.write(json.dumps(info) + "\n")
            manifest.flush()
            print(f"wrote {out_path}", flush=True)
    print(f"done in {time.time() - t0:.1f}s | files={len(files)} manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
