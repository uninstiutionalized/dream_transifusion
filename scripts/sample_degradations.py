#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torchaudio.functional as AF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from online_degrade_pairs.audio_degrader import AudioDegrader
from online_degrade_pairs.audio_file_dataset import convert_channels, load_audio, pad_crop
from train import _build_parser, _load_config_defaults


def load_train_args(config_path: str):
    parser = _build_parser()
    defaults = _load_config_defaults(config_path, parser)
    if defaults:
        parser.set_defaults(**defaults)
    return parser.parse_args(['--config', config_path, '--report-to', 'none'])


def save_wave(path: Path, audio: torch.Tensor, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = audio.detach().cpu().to(torch.float32)
    data = audio.numpy().T if audio.dim() == 2 else audio.reshape(-1).numpy()
    sf.write(path, data, sample_rate, subtype='PCM_16')


def prepare_clean(path: Path, args) -> torch.Tensor:
    audio, in_sr = load_audio(path)
    if in_sr != args.sample_rate:
        audio = AF.resample(audio, in_sr, args.sample_rate)
    audio = convert_channels(audio, args.audio_channels)
    peak = audio.abs().amax().clamp_min(1e-8)
    audio = audio / peak
    sample_size = int(round(args.sample_rate * args.seconds))
    clean, _ = pad_crop(audio, sample_size=sample_size, sample_rate=args.sample_rate, random_crop=False)
    return clean.clamp(-1, 1)


def build_degrader(args, harsh: bool = False) -> AudioDegrader:
    if not harsh:
        return AudioDegrader(
            sample_rate=args.sample_rate,
            audio_channels=args.audio_channels,
            noise_paths=args.noise_audio,
            rir_paths=args.rir_audio,
            noise_prob=args.noise_prob,
            reverb_prob=args.reverb_prob,
            clip_prob=args.clip_prob,
            lowpass_prob=args.lowpass_prob,
            downsample_prob=args.downsample_prob,
            dynamic_eq_prob=args.dynamic_eq_prob,
            snr_db_range=(args.snr_min, args.snr_max),
            clip_range=(args.clip_min, args.clip_max),
            lowpass_cutoffs=args.lowpass_cutoffs,
            downsample_rates=args.downsample_rates,
            max_degradations=args.max_degradations,
        )
    return AudioDegrader(
        sample_rate=args.sample_rate,
        audio_channels=args.audio_channels,
        noise_paths=args.noise_audio,
        rir_paths=args.rir_audio,
        noise_prob=0.9,
        reverb_prob=0.5,
        clip_prob=0.5,
        lowpass_prob=0.25,
        downsample_prob=0.25,
        dynamic_eq_prob=0.5,
        snr_db_range=(-5.0, 20.0),
        clip_range=(0.06, 0.9),
        lowpass_cutoffs=(1000, 2000, 4000, 8000, 12000, 16000),
        downsample_rates=(2000, 4000, 8000, 12000, 16000, 24000, 32000),
        max_degradations=0,
    )


def flatten_info(info: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in info.items():
        if key == 'dynamic_eq':
            out[key] = json.dumps(value, ensure_ascii=False)
        elif isinstance(value, (str, int, float)) or value is None:
            out[key] = value
        elif isinstance(value, list):
            out[key] = '+'.join(str(item) for item in value)
        else:
            out[key] = str(value)
    return out


def generate_group(clean: torch.Tensor, degrader: AudioDegrader, sample_rate: int, out_dir: Path, group: str, count: int, seed: int) -> list[dict[str, Any]]:
    rows = []
    group_dir = out_dir / group
    for idx in range(count):
        sample_seed = seed + idx
        random.seed(sample_seed)
        torch.manual_seed(sample_seed)
        degraded, info = degrader(clean, return_info=True)
        filename = f'{group}_{idx:02d}.wav'
        path = group_dir / filename
        save_wave(path, degraded, sample_rate)
        row = {
            'group': group,
            'index': idx,
            'seed': sample_seed,
            'filename': filename,
            'path': str(path),
            **flatten_info(info),
        }
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate random online-degradation samples from one clean utterance.')
    parser.add_argument('--config', default=str(PROJECT_ROOT / 'configs' / 'train_5090_fast.yaml'))
    parser.add_argument('--input', default='/root/1_DATA/111-talkers-testdata/wavs/expresso_ex01_default_ex01_default_00289.wav')
    parser.add_argument('--output-dir', default='/root/autodl-fs/1_WORK/Dream_GSR/degradation_samples/current_vs_harsh')
    parser.add_argument('--count', type=int, default=50)
    parser.add_argument('--harsh-count', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20260708)
    args = parser.parse_args()

    train_args = load_train_args(args.config)
    input_path = Path(args.input).expanduser()
    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = prepare_clean(input_path, train_args)
    clean_path = out_dir / 'clean_reference_3s.wav'
    save_wave(clean_path, clean, train_args.sample_rate)

    rows = []
    rows.extend(generate_group(clean, build_degrader(train_args, harsh=False), train_args.sample_rate, out_dir, 'current_config', args.count, args.seed))
    if args.harsh_count > 0:
        rows.extend(generate_group(clean, build_degrader(train_args, harsh=True), train_args.sample_rate, out_dir, 'old_harsh_reference', args.harsh_count, args.seed + 10000))

    metadata = {
        'input': str(input_path),
        'clean_reference': str(clean_path),
        'config': args.config,
        'sample_rate': train_args.sample_rate,
        'seconds': train_args.seconds,
        'current_config': {
            'noise_prob': train_args.noise_prob,
            'reverb_prob': train_args.reverb_prob,
            'clip_prob': train_args.clip_prob,
            'lowpass_prob': train_args.lowpass_prob,
            'downsample_prob': train_args.downsample_prob,
            'dynamic_eq_prob': train_args.dynamic_eq_prob,
            'snr_range': [train_args.snr_min, train_args.snr_max],
            'clip_range': [train_args.clip_min, train_args.clip_max],
            'max_degradations': train_args.max_degradations,
            'downsample_rates': train_args.downsample_rates,
            'lowpass_cutoffs': train_args.lowpass_cutoffs,
        },
    }
    (out_dir / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    with (out_dir / 'manifest.jsonl').open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with (out_dir / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f'clean: {clean_path}')
    print(f'output_dir: {out_dir}')
    print(f'wavs: {len(rows)}')
    print(f'manifest: {out_dir / "manifest.csv"}')


if __name__ == '__main__':
    main()
