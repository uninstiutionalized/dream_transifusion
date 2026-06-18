#!/usr/bin/env python3
"""VCTK-GSR oracle-token inference: CFM with noisy mel + GT S3 tokens from clean audio."""

import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import torch
import torchaudio
from hydra.utils import get_class
from importlib.resources import files
from omegaconf import OmegaConf
from tqdm import tqdm

from sense.infer.utils_infer import load_fm_model, load_vocoder
from sense.model.modules import MelSpec

import s3tokenizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="VCTK-GSR CFM inference with oracle S3 tokens from clean audio"
    )
    parser.add_argument("--data_root", required=True, help="VCTK-GSR-test root directory")
    parser.add_argument(
        "--clean_dir",
        default="clean",
        help="Clean reference subfolder under data_root (default: clean)",
    )
    parser.add_argument(
        "--output_root",
        default="outputs_oracle_gt_token",
        help="Output root; one subfolder per distortion type",
    )
    parser.add_argument("--dist_types", nargs="+", required=True, help="Distortion folder names to process")
    parser.add_argument("--fm_model", default="SenSE_CFM_Base")
    parser.add_argument("--fm_ckpt_file", default="ckpts/SenSE_Base/SenSE_CFM.safetensors")
    parser.add_argument("--save_sample_rate", type=int, default=16000)
    parser.add_argument("--nfestep", type=int, default=8)
    parser.add_argument("--cfg_strength", type=float, default=0.5)
    parser.add_argument("--swaysampling", type=float, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip_existing", action="store_true", help="Skip wav files that already exist")
    return parser.parse_args()


def collect_wav_files(dist_dir):
    files_list = []
    for ext in ("*.wav", "*.WAV"):
        files_list.extend(glob.glob(os.path.join(dist_dir, ext)))
    return sorted(files_list)


def encode_clean_tokens(clean_path, tokenizer, device):
    clean_wav = s3tokenizer.load_audio(clean_path).to(device)
    clean_mel = s3tokenizer.log_mel_spectrogram(clean_wav)
    mels, mel_lens = s3tokenizer.padding([clean_mel])
    codes, codes_lens = tokenizer.quantize(mels.to(device), mel_lens.to(device))
    return codes[0, : codes_lens[0].item()]


@torch.inference_mode()
def enhance_one(
    noisy_path,
    clean_path,
    output_path,
    *,
    tokenizer,
    fm_model,
    vocoder,
    wav_to_fm_mel,
    fm_mel_spec_cfg,
    fm_mel_spec_type,
    resampler_cache,
    resampler_out,
    device,
    nfe_step,
    cfg_strength,
    sway_sampling_coef,
    seed,
    save_sample_rate,
):
    gt_tokens = encode_clean_tokens(clean_path, tokenizer, device)

    noisy_audio_wav = s3tokenizer.load_audio(noisy_path).to(device)
    noisy_audio_wav_fm, sr = torchaudio.load(noisy_path)
    if noisy_audio_wav_fm.shape[0] > 1:
        noisy_audio_wav_fm = noisy_audio_wav_fm.mean(dim=0, keepdim=True)
    noisy_audio_wav_fm = noisy_audio_wav_fm.to(device)
    if sr != fm_mel_spec_cfg.target_sample_rate:
        key = (sr, fm_mel_spec_cfg.target_sample_rate)
        if key not in resampler_cache:
            resampler_cache[key] = torchaudio.transforms.Resample(
                sr, fm_mel_spec_cfg.target_sample_rate
            ).to(device)
        noisy_audio_wav_fm = resampler_cache[key](noisy_audio_wav_fm)
    noisy_audio_wav_fm = noisy_audio_wav_fm[0]
    noisy_audio_mel_fm = wav_to_fm_mel(noisy_audio_wav_fm.unsqueeze(0)).permute(0, 2, 1).to(device)

    ref_mel_lens = torch.LongTensor([0]).to(device)
    total_mel_lens = torch.LongTensor([noisy_audio_mel_fm.shape[1]]).to(device)
    total_tokens = gt_tokens.unsqueeze(0).to(device)
    target_rms = torch.sqrt(torch.mean(torch.square(noisy_audio_wav))).cpu()

    generated, _ = fm_model.sample(
        cond=noisy_audio_mel_fm,
        cond_noisy=noisy_audio_mel_fm,
        text=total_tokens,
        duration=total_mel_lens,
        lens=ref_mel_lens,
        steps=nfe_step,
        cfg_strength=cfg_strength,
        sway_sampling_coef=sway_sampling_coef,
        no_ref_audio=True,
        no_noisy_audio=False,
        no_token=False,
        seed=seed,
    )

    gen = generated[0].unsqueeze(0)
    gen_mel_spec = gen.permute(0, 2, 1).to(torch.float32)
    if fm_mel_spec_type == "vocos":
        generated_wave = vocoder.decode(gen_mel_spec).cpu()
    elif fm_mel_spec_type == "bigvgan":
        generated_wave = vocoder(gen_mel_spec).squeeze(0).cpu()
    else:
        generated_wave = vocoder(gen_mel_spec).unsqueeze(0).cpu()

    generated_wave = resampler_out(generated_wave.cpu())
    rms = torch.sqrt(torch.mean(torch.square(generated_wave)))
    generated_wave = generated_wave / rms * target_rms
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torchaudio.save(output_path, generated_wave, save_sample_rate)


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    clean_root = os.path.join(args.data_root, args.clean_dir)
    if not os.path.isdir(clean_root):
        raise FileNotFoundError(f"Clean directory not found: {clean_root}")

    print(f"[init] device={device} dist_types={args.dist_types}", flush=True)
    print(f"[init] clean_dir={clean_root}", flush=True)
    print(f"[init] output_root={args.output_root}", flush=True)

    fm_model_cfg = OmegaConf.load(str(files("sense").joinpath(f"configs/{args.fm_model}.yaml")))
    fm_model_cls = get_class(f"sense.model.{fm_model_cfg.model.backbone}")
    fm_model_arc = fm_model_cfg.model.arch
    fm_mel_spec_cfg = fm_model_cfg.model.mel_spec
    fm_mel_spec_type = fm_mel_spec_cfg.mel_spec_type

    vocoder_local_path = "src/sense/checkpoints/bigvgan_v2_24khz_100band_256x"
    if fm_mel_spec_type == "vocos":
        vocoder_local_path = "src/sense/checkpoints/vocos-mel-24khz"

    print("[init] loading vocoder ...", flush=True)
    vocoder = load_vocoder(
        vocoder_name=fm_mel_spec_type, is_local=True, local_path=vocoder_local_path, device=device
    )
    print(f"[init] loading FM from {args.fm_ckpt_file} ...", flush=True)
    fm_model = load_fm_model(
        fm_model_cls, fm_model_arc, fm_mel_spec_cfg, args.fm_ckpt_file, device=device
    )
    tokenizer = s3tokenizer.load_model(
        "speech_tokenizer_v1", download_root="src/S3Tokenizer/s3tokenizer/ckpts"
    ).to(device)

    wav_to_fm_mel = MelSpec(
        n_fft=fm_mel_spec_cfg.n_fft,
        hop_length=fm_mel_spec_cfg.hop_length,
        win_length=fm_mel_spec_cfg.win_length,
        n_mel_channels=fm_mel_spec_cfg.n_mel_channels,
        target_sample_rate=fm_mel_spec_cfg.target_sample_rate,
        mel_spec_type=fm_mel_spec_cfg.mel_spec_type,
    ).to(device)

    output_sr = (
        fm_mel_spec_cfg.output_sample_rate
        if hasattr(fm_mel_spec_cfg, "output_sample_rate")
        else fm_mel_spec_cfg.target_sample_rate
    )
    resampler_cache = {}
    resampler_out = torchaudio.transforms.Resample(output_sr, args.save_sample_rate)

    jobs = []
    missing_clean = 0
    for dist_type in args.dist_types:
        dist_dir = os.path.join(args.data_root, dist_type)
        if not os.path.isdir(dist_dir):
            raise FileNotFoundError(f"Distortion directory not found: {dist_dir}")
        out_dir = os.path.join(args.output_root, dist_type)
        os.makedirs(out_dir, exist_ok=True)
        for wav_path in collect_wav_files(dist_dir):
            clean_path = os.path.join(clean_root, os.path.basename(wav_path))
            if not os.path.isfile(clean_path):
                missing_clean += 1
                continue
            out_path = os.path.join(out_dir, os.path.basename(wav_path))
            if args.skip_existing and os.path.isfile(out_path):
                continue
            jobs.append((dist_type, wav_path, clean_path, out_path))

    if missing_clean:
        print(f"[warn] skipped {missing_clean} files without clean counterpart", flush=True)

    print(f"[init] models loaded. pending={len(jobs)} files", flush=True)
    start = time.time()
    done = 0
    for dist_type, wav_path, clean_path, out_path in tqdm(jobs, desc="oracle_cfm"):
        enhance_one(
            wav_path,
            clean_path,
            out_path,
            tokenizer=tokenizer,
            fm_model=fm_model,
            vocoder=vocoder,
            wav_to_fm_mel=wav_to_fm_mel,
            fm_mel_spec_cfg=fm_mel_spec_cfg,
            fm_mel_spec_type=fm_mel_spec_type,
            resampler_cache=resampler_cache,
            resampler_out=resampler_out,
            device=device,
            nfe_step=args.nfestep,
            cfg_strength=args.cfg_strength,
            sway_sampling_coef=args.swaysampling,
            seed=args.seed,
            save_sample_rate=args.save_sample_rate,
        )
        done += 1
        if done % 50 == 0:
            elapsed = time.time() - start
            print(f"[progress] {done}/{len(jobs)} elapsed={elapsed/3600:.2f}h dist={dist_type}", flush=True)

    elapsed = time.time() - start
    print(f"[done] processed={done} elapsed={elapsed/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
