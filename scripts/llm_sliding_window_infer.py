#!/usr/bin/env python3
"""SenSE LLM + CFM inference with sliding-window CFM decoding on long utterances."""

import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())

import torch
import torchaudio
from hydra.utils import get_class
from importlib.resources import files
from omegaconf import OmegaConf
from tqdm import tqdm

from sense.infer.utils_infer import load_fm_model, load_llm_model, load_vocoder
from sense.model.modules import MelSpec

AUDIO_EXTS = {".wav", ".flac", ".WAV", ".FLAC"}


def parse_args():
    parser = argparse.ArgumentParser(description="SenSE LLM + CFM sliding-window inference")
    parser.add_argument("--noisy_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--llm_model", default="SenSE_LLM_Base")
    parser.add_argument("--llm_ckpt_file", required=True)
    parser.add_argument("--fm_model", default="SenSE_CFM_Base")
    parser.add_argument("--fm_ckpt_file", required=True)
    parser.add_argument("--save_sample_rate", type=int, default=24000)
    parser.add_argument("--nfestep", type=int, default=8)
    parser.add_argument("--cfg_strength", type=float, default=0.5)
    parser.add_argument("--swaysampling", type=float, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--window_seconds", type=float, default=10.0)
    parser.add_argument("--crossfade_seconds", type=float, default=1.0)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    return parser.parse_args()


def collect_audio_files(root: Path):
    files_list = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in AUDIO_EXTS:
            files_list.append(path)
    return sorted(files_list)


def make_window_ranges(total_frames, window_frames, overlap_frames):
    if total_frames <= 0:
        raise ValueError("Cannot run inference on an empty mel spectrogram")
    if window_frames <= 0:
        raise ValueError("window_frames must be positive")
    if overlap_frames < 0 or overlap_frames >= window_frames:
        raise ValueError("overlap_frames must be in [0, window_frames)")

    stride = window_frames - overlap_frames
    ranges = []
    start = 0
    while start < total_frames:
        end = min(start + window_frames, total_frames)
        ranges.append((start, end))
        if end == total_frames:
            break
        start += stride
    return ranges


def tokens_for_window(tokens, start_frame, end_frame, total_frames):
    token_count = tokens.shape[-1]
    token_start = math.floor(start_frame * token_count / total_frames)
    token_end = math.ceil(end_frame * token_count / total_frames)
    token_start = min(token_start, token_count - 1)
    token_end = min(max(token_end, token_start + 1), token_count)
    return tokens[token_start:token_end]


def decode_mel(generated, vocoder, mel_spec_type):
    gen_mel_spec = generated[0].unsqueeze(0).permute(0, 2, 1).to(torch.float32)
    if mel_spec_type == "vocos":
        wave = vocoder.decode(gen_mel_spec)
    elif mel_spec_type == "bigvgan":
        wave = vocoder(gen_mel_spec).squeeze(0)
    else:
        wave = vocoder(gen_mel_spec).unsqueeze(0)

    wave = wave.detach().to(device="cpu", dtype=torch.float32)
    if wave.ndim == 1:
        wave = wave.unsqueeze(0)
    if wave.ndim != 2:
        raise ValueError(f"Vocoder returned unexpected waveform shape: {tuple(wave.shape)}")
    return wave


def append_with_crossfade(previous, current, overlap_samples):
    overlap_samples = min(overlap_samples, previous.shape[-1], current.shape[-1])
    if overlap_samples <= 0:
        return torch.cat((previous, current), dim=-1)

    fade_in = torch.linspace(0.0, 1.0, overlap_samples, dtype=previous.dtype).unsqueeze(0)
    overlap = (
        previous[..., -overlap_samples:] * (1.0 - fade_in)
        + current[..., :overlap_samples] * fade_in
    )
    return torch.cat(
        (previous[..., :-overlap_samples], overlap, current[..., overlap_samples:]),
        dim=-1,
    )


@torch.inference_mode()
def enhance_one(
    noisy_path,
    output_path,
    *,
    llm_model,
    fm_model,
    vocoder,
    wav_to_fm_mel,
    llm_mel_module,
    fm_mel_spec_cfg,
    llm_mel_spec_cfg,
    fm_mel_spec_type,
    resampler_cache,
    device,
    nfe_step,
    cfg_strength,
    sway_sampling_coef,
    seed,
    output_sr,
    window_seconds,
    crossfade_seconds,
):
    noisy_audio_fm, sr = torchaudio.load(str(noisy_path))
    if noisy_audio_fm.shape[0] > 1:
        noisy_audio_fm = noisy_audio_fm.mean(dim=0, keepdim=True)
    noisy_audio_fm = noisy_audio_fm.to(device)

    llm_key = (sr, llm_mel_spec_cfg.target_sample_rate)
    if llm_key not in resampler_cache:
        resampler_cache[llm_key] = torchaudio.transforms.Resample(
            sr, llm_mel_spec_cfg.target_sample_rate
        ).to(device)
    noisy_audio_llm = resampler_cache[llm_key](noisy_audio_fm)

    fm_key = (sr, fm_mel_spec_cfg.target_sample_rate)
    if fm_key not in resampler_cache:
        resampler_cache[fm_key] = torchaudio.transforms.Resample(
            sr, fm_mel_spec_cfg.target_sample_rate
        ).to(device)
    if sr != fm_mel_spec_cfg.target_sample_rate:
        noisy_audio_fm = resampler_cache[fm_key](noisy_audio_fm)

    noisy_audio_llm_1d = noisy_audio_llm[0]
    noisy_audio_fm_1d = noisy_audio_fm[0]

    noisy_llm_mel = llm_mel_module(noisy_audio_llm).to(device)
    noisy_llm_mel_len = torch.tensor([noisy_llm_mel.shape[-1]], device=device)
    pred_tokens = llm_model.generate(
        noisy_llm_mel.half(),
        noisy_llm_mel_len,
        noisy_audio_llm_1d.unsqueeze(0).half(),
        torch.tensor([noisy_audio_llm_1d.shape[-1]], device=device),
    )
    gen_tokens = pred_tokens[:, :-1].squeeze(0)
    if gen_tokens.numel() == 0:
        raise ValueError(f"LLM returned no tokens for {noisy_path}")

    noisy_audio_mel_fm = wav_to_fm_mel(noisy_audio_fm_1d.unsqueeze(0)).permute(0, 2, 1).to(device)
    ref_mel_lens = torch.LongTensor([0]).to(device)
    target_rms = torch.sqrt(torch.mean(torch.square(noisy_audio_llm_1d))).cpu()

    mel_frame_rate = fm_mel_spec_cfg.target_sample_rate / fm_mel_spec_cfg.hop_length
    window_frames = max(1, math.floor(window_seconds * mel_frame_rate))
    overlap_frames = max(0, round(crossfade_seconds * mel_frame_rate))
    ranges = make_window_ranges(noisy_audio_mel_fm.shape[1], window_frames, overlap_frames)

    generated_wave = None
    previous_end_frame = None
    output_samples_per_mel_frame = (
        output_sr * fm_mel_spec_cfg.hop_length / fm_mel_spec_cfg.target_sample_rate
    )
    for chunk_index, (start_frame, end_frame) in enumerate(ranges):
        noisy_chunk = noisy_audio_mel_fm[:, start_frame:end_frame]
        token_chunk = tokens_for_window(
            gen_tokens, start_frame, end_frame, noisy_audio_mel_fm.shape[1]
        ).unsqueeze(0).to(device)
        chunk_mel_lens = torch.LongTensor([noisy_chunk.shape[1]]).to(device)

        generated, _ = fm_model.sample(
            cond=noisy_chunk,
            cond_noisy=noisy_chunk,
            text=token_chunk,
            duration=chunk_mel_lens,
            lens=ref_mel_lens,
            steps=nfe_step,
            cfg_strength=cfg_strength,
            sway_sampling_coef=sway_sampling_coef,
            no_ref_audio=True,
            no_noisy_audio=False,
            no_token=False,
            seed=seed + chunk_index,
        )
        chunk_wave = decode_mel(generated, vocoder, fm_mel_spec_type)
        del generated, _

        if generated_wave is None:
            generated_wave = chunk_wave
        else:
            shared_frames = max(0, previous_end_frame - start_frame)
            shared_samples = round(shared_frames * output_samples_per_mel_frame)
            generated_wave = append_with_crossfade(
                generated_wave, chunk_wave, shared_samples
            )
        previous_end_frame = end_frame

    if output_sr != fm_mel_spec_cfg.target_sample_rate:
        out_key = (fm_mel_spec_cfg.target_sample_rate, output_sr)
        if out_key not in resampler_cache:
            resampler_cache[out_key] = torchaudio.transforms.Resample(
                fm_mel_spec_cfg.target_sample_rate, output_sr
            )
        generated_wave = resampler_cache[out_key](generated_wave.cpu())

    rms = torch.sqrt(torch.mean(torch.square(generated_wave)))
    if rms > 0 and target_rms > 0:
        generated_wave = generated_wave / rms * target_rms

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torchaudio.save(output_path, generated_wave, output_sr)


def build_jobs(noisy_dir: Path, output_dir: Path, skip_existing: bool):
    jobs = []
    for noisy_path in collect_audio_files(noisy_dir):
        rel = noisy_path.relative_to(noisy_dir)
        out_path = output_dir / rel.with_suffix(".wav")
        if skip_existing and out_path.is_file():
            continue
        jobs.append((noisy_path, out_path))
    return jobs


def main():
    args = parse_args()
    if args.window_seconds <= 0:
        raise ValueError("--window_seconds must be positive")
    if args.crossfade_seconds < 0 or args.crossfade_seconds >= args.window_seconds:
        raise ValueError(
            "--crossfade_seconds must be non-negative and smaller than --window_seconds"
        )

    device = args.device if torch.cuda.is_available() else "cpu"
    noisy_dir = Path(args.noisy_dir)
    output_dir = Path(args.output_dir)
    if not noisy_dir.is_dir():
        raise FileNotFoundError(f"Noisy directory not found: {noisy_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    llm_model_cfg = OmegaConf.load(str(files("sense").joinpath(f"configs/{args.llm_model}.yaml")))
    llm_model_cls = get_class(f"sense.model.{llm_model_cfg.model.backbone}")
    llm_mel_spec_cfg = llm_model_cfg.model.mel_spec

    fm_model_cfg = OmegaConf.load(str(files("sense").joinpath(f"configs/{args.fm_model}.yaml")))
    fm_model_cls = get_class(f"sense.model.{fm_model_cfg.model.backbone}")
    fm_model_arc = fm_model_cfg.model.arch
    fm_mel_spec_cfg = fm_model_cfg.model.mel_spec
    fm_mel_spec_type = fm_mel_spec_cfg.mel_spec_type

    vocoder_local_path = "src/sense/checkpoints/bigvgan_v2_24khz_100band_256x"
    if fm_mel_spec_type == "vocos":
        vocoder_local_path = "src/sense/checkpoints/vocos-mel-24khz"

    print(f"[init] device={device}", flush=True)
    print(f"[init] noisy_dir={noisy_dir}", flush=True)
    print(f"[init] output_dir={output_dir}", flush=True)
    print(f"[init] llm_ckpt={args.llm_ckpt_file}", flush=True)
    print(f"[init] fm_ckpt={args.fm_ckpt_file}", flush=True)
    print(f"[init] shard={args.shard_id}/{args.num_shards}", flush=True)
    print(
        f"[init] sliding window={args.window_seconds:g}s "
        f"crossfade={args.crossfade_seconds:g}s",
        flush=True,
    )

    print("[init] loading vocoder ...", flush=True)
    vocoder = load_vocoder(
        vocoder_name=fm_mel_spec_type, is_local=True, local_path=vocoder_local_path, device=device
    )
    print(f"[init] loading LLM from {args.llm_ckpt_file} ...", flush=True)
    llm_model = load_llm_model(
        llm_model_cls, llm_model_cfg.model.arch, args.llm_ckpt_file, device=device
    )
    print(f"[init] loading FM from {args.fm_ckpt_file} ...", flush=True)
    fm_model = load_fm_model(
        fm_model_cls, fm_model_arc, fm_mel_spec_cfg, args.fm_ckpt_file, device=device
    )

    wav_to_fm_mel = MelSpec(
        n_fft=fm_mel_spec_cfg.n_fft,
        hop_length=fm_mel_spec_cfg.hop_length,
        win_length=fm_mel_spec_cfg.win_length,
        n_mel_channels=fm_mel_spec_cfg.n_mel_channels,
        target_sample_rate=fm_mel_spec_cfg.target_sample_rate,
        mel_spec_type=fm_mel_spec_cfg.mel_spec_type,
    ).to(device)
    llm_mel_module = MelSpec(
        n_fft=llm_mel_spec_cfg.n_fft,
        hop_length=llm_mel_spec_cfg.hop_length,
        win_length=llm_mel_spec_cfg.win_length,
        n_mel_channels=llm_mel_spec_cfg.n_mel_channels,
        target_sample_rate=llm_mel_spec_cfg.target_sample_rate,
        mel_spec_type=llm_mel_spec_cfg.mel_spec_type,
    ).to(device)

    resampler_cache = {}
    jobs = build_jobs(noisy_dir, output_dir, skip_existing=False)
    if args.num_shards < 1 or args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError(f"Invalid shard: shard_id={args.shard_id} num_shards={args.num_shards}")
    if args.num_shards > 1:
        jobs = jobs[args.shard_id :: args.num_shards]
    if args.skip_existing:
        jobs = [job for job in jobs if not job[1].is_file()]

    print(f"[init] models loaded. pending={len(jobs)} files", flush=True)
    start = time.time()
    for noisy_path, out_path in tqdm(jobs, desc="llm_cfm"):
        enhance_one(
            noisy_path,
            str(out_path),
            llm_model=llm_model,
            fm_model=fm_model,
            vocoder=vocoder,
            wav_to_fm_mel=wav_to_fm_mel,
            llm_mel_module=llm_mel_module,
            fm_mel_spec_cfg=fm_mel_spec_cfg,
            llm_mel_spec_cfg=llm_mel_spec_cfg,
            fm_mel_spec_type=fm_mel_spec_type,
            resampler_cache=resampler_cache,
            device=device,
            nfe_step=args.nfestep,
            cfg_strength=args.cfg_strength,
            sway_sampling_coef=args.swaysampling,
            seed=args.seed,
            output_sr=args.save_sample_rate,
            window_seconds=args.window_seconds,
            crossfade_seconds=args.crossfade_seconds,
        )

    elapsed = time.time() - start
    print(f"[done] processed={len(jobs)} elapsed={elapsed / 60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
