from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
import torchaudio.functional as AF

from sense.inference_defaults import CFG_STRENGTH, NFE_STEPS, SEED, SWAY_SAMPLING_COEF


def variable_window_starts(num_samples: int, window_samples: int, hop_samples: int) -> list[int]:
    """Return fixed-hop starts; the final variable-length window may be short."""
    if window_samples <= 0:
        raise ValueError(f"window_samples must be positive, got {window_samples}")
    if hop_samples <= 0 or hop_samples > window_samples:
        raise ValueError(
            f"hop_samples must be in (0, window_samples], got hop={hop_samples}, window={window_samples}"
        )
    if num_samples <= 0:
        return [0]
    starts = [0]
    while starts[-1] + window_samples < num_samples:
        starts.append(starts[-1] + hop_samples)
    return starts


def fit_waveform_length(waveform: torch.Tensor, target_length: int) -> torch.Tensor:
    waveform = waveform.reshape(-1)
    if waveform.numel() >= target_length:
        return waveform[:target_length]
    return F.pad(waveform, (0, target_length - waveform.numel()))


def stitch_chunks_with_crossfade(
    chunks: list[torch.Tensor], starts: list[int], total_samples: int
) -> torch.Tensor:
    """Stitch time-aligned waveform chunks using Dream-GSR's linear crossfade."""
    if not chunks:
        return torch.zeros(total_samples, dtype=torch.float32)
    output = chunks[0].reshape(-1).clone()
    for start, raw_chunk in zip(starts[1:], chunks[1:]):
        chunk = raw_chunk.reshape(-1).to(output)
        overlap = int(output.numel()) - int(start)
        if overlap > 0:
            overlap = min(overlap, int(output.numel()), int(chunk.numel()))
            fade_out = torch.linspace(1.0, 0.0, overlap, device=output.device, dtype=output.dtype)
            fade_in = 1.0 - fade_out
            output[-overlap:] = output[-overlap:] * fade_out + chunk[:overlap] * fade_in
            output = torch.cat([output, chunk[overlap:]])
        elif overlap == 0:
            output = torch.cat([output, chunk])
        else:
            output = torch.cat([output, output.new_zeros(-overlap), chunk])
    return fit_waveform_length(output, total_samples)


def trim_generated_tokens(
    tokens: torch.Tensor,
    *,
    eos_id: int = 4098,
    codebook_size: int = 4096,
    max_tokens: int | None = None,
) -> torch.Tensor:
    """Keep audio codes before the first EOS and discard all special ids."""
    tokens = tokens.reshape(-1).long()
    eos_positions = torch.nonzero(tokens == int(eos_id), as_tuple=False)
    if eos_positions.numel():
        tokens = tokens[: int(eos_positions[0, 0])]
    tokens = tokens[(tokens >= 0) & (tokens < int(codebook_size))]
    if max_tokens is not None:
        tokens = tokens[: int(max_tokens)]
    return tokens


def _mono(waveform: torch.Tensor) -> torch.Tensor:
    if waveform.ndim == 1:
        return waveform.float()
    if waveform.ndim == 2:
        return waveform.float().mean(0)
    raise ValueError(f"Expected [T] or [C,T] waveform, got {tuple(waveform.shape)}")


def _resample(waveform: torch.Tensor, source_rate: int, target_rate: int) -> torch.Tensor:
    if int(source_rate) == int(target_rate):
        return waveform
    return AF.resample(waveform, int(source_rate), int(target_rate))


def _module_dtype(module: torch.nn.Module) -> torch.dtype:
    return next(module.parameters()).dtype


def _decode_vocoder(vocoder, mel: torch.Tensor, mel_spec_type: str) -> torch.Tensor:
    mel = mel.permute(0, 2, 1).float()
    if mel_spec_type == "vocos":
        waveform = vocoder.decode(mel)
    elif mel_spec_type in {"bigvgan", "bigvgan_qwen"}:
        waveform = vocoder(mel)
    else:
        raise ValueError(f"Unsupported vocoder/mel type: {mel_spec_type}")
    return waveform.reshape(-1)


@torch.inference_mode()
def _reference_conditions(
    reference: torch.Tensor,
    reference_sample_rate: int,
    *,
    fm_sample_rate: int,
    fm_mel_spec,
    s3_tokenizer,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    import s3tokenizer

    reference = _mono(reference)
    ref_fm = _resample(reference, reference_sample_rate, fm_sample_rate).to(device)
    ref_mel = fm_mel_spec(ref_fm.unsqueeze(0)).permute(0, 2, 1)
    ref_16k = _resample(reference, reference_sample_rate, 16_000).to(device)
    token_mel = s3tokenizer.log_mel_spectrogram(ref_16k)
    token_mel = token_mel.unsqueeze(0) if token_mel.ndim == 2 else token_mel
    token_length = torch.tensor([token_mel.shape[-1]], dtype=torch.long, device=device)
    codes, code_lengths = s3_tokenizer.quantize(token_mel, token_length)
    return ref_mel, codes[0, : int(code_lengths[0])].long()


@torch.inference_mode()
def enhance_waveform_chunked(
    noisy_waveform: torch.Tensor,
    noisy_sample_rate: int,
    *,
    llm_model,
    fm_model,
    vocoder,
    llm_mel_spec,
    fm_mel_spec,
    llm_sample_rate: int = 16_000,
    fm_sample_rate: int = 24_000,
    output_sample_rate: int = 24_000,
    fm_mel_spec_type: str = "bigvgan",
    window_seconds: float = 10.0,
    hop_seconds: float = 9.0,
    token_rate: float = 50.0,
    token_eos: int = 4098,
    token_length_slack: float = 1.2,
    reference_waveform: torch.Tensor | None = None,
    reference_sample_rate: int | None = None,
    s3_tokenizer: Any | None = None,
    no_ref_audio: bool = True,
    no_noisy_audio: bool = False,
    no_token: bool = False,
    nfe_steps: int = NFE_STEPS,
    cfg_strength: float = CFG_STRENGTH,
    sway_sampling_coef: float | None = SWAY_SAMPLING_COEF,
    seed: int | None = SEED,
    device: torch.device | str = "cuda",
):
    """Enhance arbitrary-length speech with <=10 s SenSE windows and fixed hop."""
    if window_seconds <= 0:
        raise ValueError(f"window_seconds must be positive, got {window_seconds}")
    if hop_seconds <= 0 or hop_seconds > window_seconds:
        raise ValueError(
            f"hop_seconds must be in (0, window_seconds], got hop={hop_seconds}, window={window_seconds}"
        )
    if not no_ref_audio and (reference_waveform is None or s3_tokenizer is None):
        raise ValueError("Reference-mode chunking requires reference_waveform and s3_tokenizer")

    noisy = _mono(noisy_waveform)
    noisy_rms = noisy.square().mean().sqrt()
    noisy_llm = _resample(noisy, noisy_sample_rate, llm_sample_rate)
    noisy_fm = _resample(noisy, noisy_sample_rate, fm_sample_rate)
    window_samples = int(round(window_seconds * llm_sample_rate))
    hop_samples = int(round(hop_seconds * llm_sample_rate))
    starts = variable_window_starts(noisy_llm.numel(), window_samples, hop_samples)

    ref_mel = ref_tokens = None
    if not no_ref_audio:
        ref_mel, ref_tokens = _reference_conditions(
            reference_waveform,
            int(reference_sample_rate or noisy_sample_rate),
            fm_sample_rate=fm_sample_rate,
            fm_mel_spec=fm_mel_spec,
            s3_tokenizer=s3_tokenizer,
            device=device,
        )

    chunks: list[torch.Tensor] = []
    output_starts: list[int] = []
    token_counts: list[int] = []
    llm_dtype = _module_dtype(llm_model)
    for index, start in enumerate(starts):
        valid_llm = min(window_samples, int(noisy_llm.numel()) - start)
        end = start + valid_llm
        llm_chunk = noisy_llm[start:end].to(device)
        llm_mel = llm_mel_spec(llm_chunk.unsqueeze(0)).permute(0, 2, 1).to(llm_dtype)
        llm_mel_length = torch.tensor([llm_mel.shape[1]], dtype=torch.long, device=device)
        expected_tokens = max(1, int(math.ceil(valid_llm / llm_sample_rate * token_rate)))
        generated_cap = max(8, int(math.ceil(expected_tokens * token_length_slack)) + 8)
        predicted = llm_model.generate(
            llm_mel,
            llm_mel_length,
            max_new_tokens=generated_cap,
        )
        predicted = trim_generated_tokens(
            predicted[0], eos_id=token_eos, max_tokens=generated_cap
        )
        if predicted.numel() == 0:
            raise RuntimeError(f"SenSE LLM generated no valid S3 codes for window {index}")
        token_counts.append(int(predicted.numel()))

        fm_start = int(round(start * fm_sample_rate / llm_sample_rate))
        fm_valid = max(1, int(round(valid_llm * fm_sample_rate / llm_sample_rate)))
        fm_chunk = fit_waveform_length(noisy_fm[fm_start : fm_start + fm_valid], fm_valid).to(device)
        noisy_mel = fm_mel_spec(fm_chunk.unsqueeze(0)).permute(0, 2, 1)
        noisy_mel_length = torch.tensor([noisy_mel.shape[1]], dtype=torch.long, device=device)

        if no_ref_audio:
            condition = torch.zeros_like(noisy_mel)
            condition_length = noisy_mel_length
            total_tokens = predicted.unsqueeze(0).to(device)
        else:
            condition = ref_mel
            condition_length = torch.tensor([ref_mel.shape[1]], dtype=torch.long, device=device)
            total_tokens = torch.cat([ref_tokens, predicted.to(device)]).unsqueeze(0)

        generated, _ = fm_model.sample(
            cond=condition,
            cond_noisy=noisy_mel,
            text=total_tokens,
            duration=noisy_mel_length,
            lens=condition_length,
            steps=nfe_steps,
            cfg_strength=cfg_strength,
            sway_sampling_coef=sway_sampling_coef,
            no_ref_audio=no_ref_audio,
            no_noisy_audio=no_noisy_audio,
            no_token=no_token,
            seed=None if seed is None else int(seed) + index,
        )
        generated_mel = generated
        if not no_ref_audio:
            generated_mel = generated_mel[:, ref_mel.shape[1] :, :]
        decoded = _decode_vocoder(vocoder, generated_mel, fm_mel_spec_type).cpu()
        output_valid = max(1, int(round(valid_llm * output_sample_rate / llm_sample_rate)))
        chunks.append(fit_waveform_length(decoded, output_valid))
        output_starts.append(int(round(start * output_sample_rate / llm_sample_rate)))

    output_total = int(round(noisy.numel() * output_sample_rate / noisy_sample_rate))
    enhanced = stitch_chunks_with_crossfade(chunks, output_starts, output_total)
    enhanced_rms = enhanced.square().mean().sqrt()
    if noisy_rms > 0 and enhanced_rms > 0:
        enhanced = enhanced * (noisy_rms.cpu() / enhanced_rms)
    info = {
        "window_seconds": float(window_seconds),
        "hop_seconds": float(hop_seconds),
        "overlap_seconds": float(window_seconds - hop_seconds),
        "num_windows": len(starts),
        "window_starts": starts,
        "token_counts": token_counts,
        "output_sample_rate": int(output_sample_rate),
        "output_samples": int(output_total),
    }
    return enhanced.unsqueeze(0), info
