#!/usr/bin/env python3
"""Inspect collapsed Dream-GSR restorations with token and sampling diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import soundfile as sf
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_gsr import (
    load_model_and_codec,
    load_train_args,
    metrics_for_pair,
    restore_one,
)


DEFAULT_EVAL_DIR = Path('/root/autodl-fs/1_WORK/Dream_GSR/evals/shift_fp32_150k_step64_20items')
DEFAULT_CHECKPOINT = Path(
    '/root/autodl-fs/1_WORK/Dream_GSR/runs/'
    'mel_wavlm50_transformer_instruct_wavlmlarge_lora_48k_shift_fp32/checkpoint_step_00150000.pt'
)
DEFAULT_BAD_FILENAMES = (
    'expresso_ex01_laughing_ex01_laughing_00267.wav',
    'expresso_ex01_sad_ex01_sad_00290.wav',
    'expresso_ex02_default_ex02_default_00267.wav',
    'expresso_ex02_emphasis_ex02_default_emphasis_00096.wav',
    'expresso_ex02_happy_ex02_happy_00267.wav',
    'expresso_ex02_laughing_ex02_laughing_00267.wav',
    'expresso_ex02_whisper_ex02_whisper_00267.wav',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(PROJECT_ROOT / 'configs' / 'train_5090_plus.yaml'))
    parser.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    parser.add_argument('--eval-dir', default=str(DEFAULT_EVAL_DIR))
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--filenames', nargs='*', default=list(DEFAULT_BAD_FILENAMES))
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--stochastic-samples', type=int, default=4)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--seed', type=int, default=20260712)
    parser.add_argument('--device', default='cuda:0')
    return parser.parse_args()


def load_metrics(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    with path.open(newline='', encoding='utf-8') as handle:
        return {(row['filename'], row['source']): row for row in csv.DictReader(handle)}


def longest_constant_run(codes: list[int]) -> tuple[int, int | None]:
    if not codes:
        return 0, None
    best_length = current_length = 1
    best_code = current_code = codes[0]
    for code in codes[1:]:
        if code == current_code:
            current_length += 1
        else:
            current_code = code
            current_length = 1
        if current_length > best_length:
            best_length = current_length
            best_code = current_code
    return best_length, best_code


def code_stats(codes: torch.Tensor, clean_codes: torch.Tensor) -> dict[str, Any]:
    values = [int(value) for value in codes.flatten().tolist()]
    counts = Counter(values)
    mode_code, mode_count = counts.most_common(1)[0]
    longest_run, longest_code = longest_constant_run(values)
    clean = clean_codes.flatten().to(dtype=torch.long)
    predicted = codes.flatten().to(dtype=torch.long)
    return {
        'length': len(values),
        'unique_codes': len(counts),
        'mode_code': mode_code,
        'mode_fraction': mode_count / max(1, len(values)),
        'code_62_fraction': counts.get(62, 0) / max(1, len(values)),
        'longest_constant_run': longest_run,
        'longest_run_code': longest_code,
        'token_accuracy_vs_clean': float(predicted.eq(clean).float().mean()),
        'top_codes': [{'code': code, 'count': count, 'fraction': count / len(values)} for code, count in counts.most_common(12)],
    }


def waveform_stats(path: Path) -> dict[str, float]:
    audio, sample_rate = sf.read(path, dtype='float32', always_2d=True)
    mono = audio.mean(axis=1)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
    relative_threshold = max(peak * 0.01, 1e-5)
    active_fraction = float(np.mean(np.abs(mono) >= relative_threshold)) if mono.size else 0.0
    if mono.size >= 1024:
        frames = np.lib.stride_tricks.sliding_window_view(mono, 1024)[::512]
        spectrum = np.abs(np.fft.rfft(frames * np.hanning(1024), axis=-1)) + 1e-8
        flatness = float(np.mean(np.exp(np.mean(np.log(spectrum), axis=-1)) / np.mean(spectrum, axis=-1)))
    else:
        flatness = float('nan')
    return {
        'sample_rate': float(sample_rate),
        'duration_seconds': float(mono.size / sample_rate),
        'peak': peak,
        'rms': rms,
        'active_fraction': active_fraction,
        'spectral_flatness': flatness,
    }


def effect_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    effect_counts: Counter[str] = Counter()
    snrs = []
    clip_bounds = []
    lowpasses = []
    downsamples = []
    for row in rows:
        info = row.get('degrade_info', {})
        effect_counts.update(info.get('applied', []))
        for key, target in (
            ('snr_db', snrs),
            ('clip_bound', clip_bounds),
            ('lowpass_cutoff', lowpasses),
            ('downsample_rate', downsamples),
        ):
            if key in info:
                target.append(float(info[key]))
    count = max(1, len(rows))
    return {
        'count': len(rows),
        'effect_fraction': {name: effect_counts[name] / count for name in sorted(effect_counts)},
        'mean_snr_db': mean(snrs) if snrs else None,
        'mean_clip_bound': mean(clip_bounds) if clip_bounds else None,
        'mean_lowpass_cutoff': mean(lowpasses) if lowpasses else None,
        'mean_downsample_rate': mean(downsamples) if downsamples else None,
    }


def finite_mean(rows: list[dict[str, float]], key: str) -> float | None:
    values = [row[key] for row in rows if key in row and math.isfinite(row[key])]
    return mean(values) if values else None


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)

    eval_dir = Path(args.eval_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else eval_dir / 'bad_case_study'
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / 'audio'
    audio_dir.mkdir(exist_ok=True)

    rows = [json.loads(line) for line in (eval_dir / 'manifest.jsonl').read_text(encoding='utf-8').splitlines() if line]
    selected = [row for row in rows if row['filename'] in set(args.filenames)]
    if not selected:
        raise ValueError('None of --filenames appeared in manifest.jsonl')
    metric_rows = load_metrics(eval_dir / 'metrics.csv')

    train_args = load_train_args(args.config)
    model, codec, resolved_checkpoint = load_model_and_codec(train_args, args.checkpoint, args.device)

    case_reports = []
    for case_index, row in enumerate(selected):
        filename = row['filename']
        stem = Path(filename).stem
        clean_path = Path(row['clean_path'])
        degraded_path = Path(row['degraded_path'])
        clean_codes = codec.encode_wav(codec.load_wav(str(clean_path))).cpu()
        runs = []
        stochastic_codes: list[torch.Tensor] = []
        run_specs = [('greedy', 0.0, args.seed + case_index * 1000)]
        run_specs.extend(
            (f'sample_{sample_index:02d}', args.temperature, args.seed + case_index * 1000 + sample_index)
            for sample_index in range(1, args.stochastic_samples + 1)
        )

        for label, temperature, seed in run_specs:
            torch.manual_seed(seed)
            np.random.seed(seed % (2**32))
            random.seed(seed)
            output_path = audio_dir / f'{stem}_{label}.wav'
            details = restore_one(
                degraded_path=degraded_path,
                clean_path=clean_path,
                output_path=output_path,
                codec=codec,
                model=model,
                source_sample_rate=train_args.sample_rate,
                steps=args.steps,
                temperature=temperature,
                prompt=row['prompt'],
                return_details=True,
            )
            assert details is not None
            codes = details['codes'].squeeze(0)
            if label != 'greedy':
                stochastic_codes.append(codes.detach().cpu().flatten())
            run_report = {
                'label': label,
                'temperature': temperature,
                'seed': seed,
                'audio_path': str(output_path),
                'code_stats': code_stats(codes, clean_codes),
                'audio_stats': waveform_stats(output_path),
                'metrics_vs_clean': metrics_for_pair(clean_path, output_path, train_args.sample_rate, False),
                'trajectory': details['trajectory'],
            }
            runs.append(run_report)
            (output_dir / f'{stem}_{label}.json').write_text(
                json.dumps(run_report, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8'
            )

        pairwise_agreements = []
        for index, first in enumerate(stochastic_codes):
            for second in stochastic_codes[index + 1:]:
                pairwise_agreements.append(float(first.eq(second).float().mean()))

        case_reports.append({
            'filename': filename,
            'prompt': row['prompt'],
            'degrade_info': row['degrade_info'],
            'clean_path': str(clean_path),
            'degraded_path': str(degraded_path),
            'clean_audio_stats': waveform_stats(clean_path),
            'degraded_audio_stats': waveform_stats(degraded_path),
            'original_metrics': {
                'degraded': metric_rows.get((filename, 'degraded'), {}),
                'restored': metric_rows.get((filename, 'restored'), {}),
            },
            'runs': runs,
            'stochastic_pairwise_code_agreement': mean(pairwise_agreements) if pairwise_agreements else None,
        })
        print(f'finished {case_index + 1}/{len(selected)}: {filename}', flush=True)

    selected_set = {row['filename'] for row in selected}
    other_rows = [row for row in rows if row['filename'] not in selected_set]
    bad_degraded_stats = [case['degraded_audio_stats'] for case in case_reports]
    other_degraded_stats = [waveform_stats(Path(row['degraded_path'])) for row in other_rows]
    report = {
        'checkpoint': str(resolved_checkpoint),
        'eval_dir': str(eval_dir),
        'settings': vars(args),
        'bad_case_degradation_summary': effect_summary(selected),
        'other_case_degradation_summary': effect_summary(other_rows),
        'degraded_waveform_comparison': {
            'bad': {key: finite_mean(bad_degraded_stats, key) for key in ('rms', 'active_fraction', 'spectral_flatness')},
            'other': {key: finite_mean(other_degraded_stats, key) for key in ('rms', 'active_fraction', 'spectral_flatness')},
        },
        'cases': case_reports,
    }
    (output_dir / 'report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8'
    )
    print(f'done: {output_dir}', flush=True)


if __name__ == '__main__':
    main()
