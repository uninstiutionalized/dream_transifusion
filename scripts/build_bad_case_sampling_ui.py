#!/usr/bin/env python3
"""Build Eval-UI data with three degradations and three sampled restores per bad case."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_bad_cases import DEFAULT_BAD_FILENAMES, code_stats
from scripts.eval_gsr import (
    build_degrader,
    load_model_and_codec,
    load_train_args,
    make_prompt_sampler,
    metrics_for_pair,
    prompt_for_sample,
    restore_one,
    save_wave,
)
from online_degrade_pairs.audio_file_dataset import convert_channels, load_audio


DEFAULT_SOURCE_EVAL = Path('/root/autodl-fs/1_WORK/Dream_GSR/evals/shift_fp32_150k_step64_20items')
DEFAULT_CHECKPOINT = Path(
    '/root/autodl-fs/1_WORK/Dream_GSR/runs/'
    'mel_wavlm50_transformer_instruct_wavlmlarge_lora_48k_shift_fp32/checkpoint_step_00150000.pt'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(PROJECT_ROOT / 'configs' / 'train_5090_plus.yaml'))
    parser.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    parser.add_argument('--source-eval-dir', default=str(DEFAULT_SOURCE_EVAL))
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--filenames', nargs='*', default=list(DEFAULT_BAD_FILENAMES))
    parser.add_argument('--degradation-variants', type=int, default=3)
    parser.add_argument('--restore-samples', type=int, default=3)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--seed', type=int, default=20260712)
    parser.add_argument('--device', default='cuda:0')
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def write_metrics_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    source_eval_dir = Path(args.source_eval_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else source_eval_dir / 'bad_case_sampling_ui'
    audio_root = output_dir / 'audio'
    output_dir.mkdir(parents=True, exist_ok=True)

    source_rows = [json.loads(line) for line in (source_eval_dir / 'manifest.jsonl').read_text(encoding='utf-8').splitlines() if line]
    wanted = set(args.filenames)
    cases = [row for row in source_rows if row['filename'] in wanted]
    if not cases:
        raise ValueError('None of --filenames appeared in source manifest')

    train_args = load_train_args(args.config)
    degrader = build_degrader(train_args)
    prompt_sampler = make_prompt_sampler(train_args, disabled=False)
    model, codec, resolved_checkpoint = load_model_and_codec(train_args, args.checkpoint, args.device)

    manifest_rows: list[dict] = []
    metric_rows: list[dict] = []
    variants: list[dict] = []

    for case_index, source_row in enumerate(cases, start=1):
        filename = source_row['filename']
        subset = f'{case_index:02d}_{Path(filename).stem}'
        clean_path = Path(source_row['clean_path'])
        clean, sample_rate = load_audio(clean_path)
        clean = convert_channels(clean, train_args.audio_channels)
        if sample_rate != train_args.sample_rate:
            raise ValueError(f'Expected {train_args.sample_rate} Hz clean file, got {sample_rate}: {clean_path}')
        clean_codes = codec.encode_wav(codec.load_wav(str(clean_path))).cpu()

        for degrade_index in range(1, args.degradation_variants + 1):
            degradation_seed = args.seed + case_index * 10_000 + degrade_index * 100
            set_seed(degradation_seed)
            degraded, degrade_info = degrader(clean, return_info=True)
            prompt, prompt_metadata = prompt_for_sample(prompt_sampler, degrade_info)
            stem = Path(filename).stem
            sample_dir = audio_root / subset
            degraded_path = sample_dir / f'{stem}_degrade_{degrade_index:02d}.wav'
            save_wave(degraded_path, degraded, train_args.sample_rate)
            degraded_metrics = metrics_for_pair(clean_path, degraded_path, train_args.sample_rate, False)
            variants.append({
                'case_id': subset,
                'filename': filename,
                'degradation_variant': degrade_index,
                'degradation_seed': degradation_seed,
                'degraded_path': str(degraded_path),
                'degrade_info': degrade_info,
                'prompt': prompt,
                'prompt_metadata': prompt_metadata,
                'metrics_vs_clean': degraded_metrics,
            })

            for sample_index in range(1, args.restore_samples + 1):
                sampling_seed = degradation_seed + sample_index
                set_seed(sampling_seed)
                restored_path = sample_dir / f'{stem}_degrade_{degrade_index:02d}_sample_{sample_index:02d}.wav'
                details = restore_one(
                    degraded_path=degraded_path,
                    clean_path=clean_path,
                    output_path=restored_path,
                    codec=codec,
                    model=model,
                    source_sample_rate=train_args.sample_rate,
                    steps=args.steps,
                    temperature=args.temperature,
                    prompt=prompt,
                    return_details=True,
                )
                assert details is not None
                restored_metrics = metrics_for_pair(clean_path, restored_path, train_args.sample_rate, False)
                key = f'{subset}/degrade_{degrade_index:02d}_sample_{sample_index:02d}'
                manifest_rows.append({
                    'key': key,
                    'subset': subset,
                    'filename': f'{filename} | degrade {degrade_index:02d} | sample {sample_index:02d}',
                    'clean_path': str(clean_path),
                    'degraded_path': str(degraded_path),
                    'restored_path': str(restored_path),
                    'prompt': prompt,
                    'prompt_metadata': prompt_metadata,
                    'degrade_info': degrade_info,
                    'sampling': {
                        'sampling_seed': sampling_seed,
                        'sample_index': sample_index,
                        'temperature': args.temperature,
                        'token_stats': code_stats(details['codes'].squeeze(0), clean_codes),
                    },
                    'checkpoint': str(resolved_checkpoint),
                    'steps': args.steps,
                    'temperature': args.temperature,
                })
                metric_rows.append({'key': key, 'subset': subset, 'filename': filename, 'source': 'degraded', **degraded_metrics})
                metric_rows.append({'key': key, 'subset': subset, 'filename': filename, 'source': 'restored', **restored_metrics})
            print(f'finished case {case_index}/{len(cases)} degradation {degrade_index}/{args.degradation_variants}: {filename}', flush=True)

    write_jsonl(output_dir / 'manifest.jsonl', manifest_rows)
    write_metrics_csv(output_dir / 'metrics.csv', metric_rows)
    (output_dir / 'sampling_plan.json').write_text(
        json.dumps({
            'checkpoint': str(resolved_checkpoint),
            'config': args.config,
            'settings': vars(args),
            'variants': variants,
        }, ensure_ascii=False, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    print(f'done: {output_dir} rows={len(manifest_rows)}', flush=True)


if __name__ == '__main__':
    main()
