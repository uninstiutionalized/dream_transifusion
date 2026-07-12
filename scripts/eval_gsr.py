"""
cd /root/Dream_GSR

/root/miniconda3/envs/train_dream/bin/python scripts/eval_gsr.py \
  --limit 20 \
  --checkpoint /root/autodl-fs/1_WORK/Dream_GSR/runs/mel_wavlm_lora_48k_b4_ga4_5090_fast/checkpoint_step_00030000.pt \
  --steps 32 \
  --output-dir /root/autodl-fs/1_WORK/Dream_GSR/evals/gsr_40k_111_limit20
  
"""

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as AF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = Path('/root/autodl-fs/1_WORK/audio-tokenizer-benchmark')
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BENCHMARK_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_ROOT))

from benchmark.metrics import calculate_metrics
from enhance_dream.dream_audio_adapter import (
    COND_END,
    COND_START,
    TASK_RESTORE,
    TEXT_END,
    TEXT_START,
    TGT_END,
    TGT_START,
    DreamAudioEnhancer,
    shift_logits_for_next_token,
)
from enhance_dream.wavtokenizer_codec import WavTokenizerCodec
from online_degrade_pairs.audio_degrader import AudioDegrader
from online_degrade_pairs.audio_file_dataset import convert_channels, load_audio, pad_crop
from online_degrade_pairs.prompt_sampler import DegradationPromptSampler
from train import (
    _build_parser,
    _load_config_defaults,
    freeze_for_train_mode,
    cast_trainable_parameters,
    load_resume_checkpoint,
    load_trainable_state,
    set_seed,
    torch_dtype,
)

AUDIO_EXTS = {'.wav', '.flac', '.mp3', '.ogg', '.opus', '.m4a', '.aif', '.aiff'}
DEFAULT_RUN_DIR = Path('/root/autodl-fs/1_WORK/Dream_GSR/runs/mel_wavlm_lora_48k_b4_ga4_5090_fast')
DEFAULT_TEST_ROOT = Path('/root/1_DATA/111-talkers-testdata')
DEFAULT_OUTPUT_DIR = Path('/root/autodl-fs/1_WORK/Dream_GSR/evals/gsr_40k_111_talkers')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate Dream-GSR checkpoints on paired sets or 111-talkers metadata+wavs clean sets.', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config', default=str(PROJECT_ROOT / 'configs' / 'train_5090_fast.yaml'))
    parser.add_argument('--checkpoint', default=str(DEFAULT_RUN_DIR / 'latest.pt'))
    parser.add_argument('--test-root', default=str(DEFAULT_TEST_ROOT))
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--subsets', nargs='*', default=None, help='For paired datasets: degradation subset directories. Ignored for metadata+wavs datasets.')
    parser.add_argument('--limit', type=int, default=12, help='Max files per subset. Use 0 for all files.')
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--include-compatibility', action=argparse.BooleanOptionalAction, default=True, help='Include PESQ/STOI/ESTOI if installed.')
    parser.add_argument('--skip-existing', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--no-text-prompt', action='store_true', help='Override config and use an empty/default prompt.')
    parser.add_argument('--write-degraded-metrics-only', action='store_true', help='Do not load the model; only compute clean-vs-degraded metrics.')
    return parser.parse_args()


def load_train_args(config_path: str) -> argparse.Namespace:
    parser = _build_parser()
    defaults = _load_config_defaults(config_path, parser)
    if defaults:
        parser.set_defaults(**defaults)
    return parser.parse_args(['--config', config_path, '--report-to', 'none'])


def audio_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS and not p.name.startswith('._'))


def is_metadata_wavs_dataset(test_root: Path) -> bool:
    return (test_root / 'testset_metadata.csv').is_file() and (test_root / 'wavs').is_dir()


def load_metadata_rows(test_root: Path) -> list[dict[str, str]]:
    metadata_path = test_root / 'testset_metadata.csv'
    with metadata_path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def stable_sample_seed(seed: int, key: str) -> int:
    digest = hashlib.sha1(key.encode('utf-8')).hexdigest()[:8]
    return seed + int(digest, 16)


def save_wave(path: Path, audio: torch.Tensor, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = audio.detach().cpu().to(torch.float32)
    if audio.dim() == 2:
        data = audio.numpy().T
    else:
        data = audio.reshape(-1).numpy()
    sf.write(path, data, sample_rate, subtype='PCM_16')


def prepare_clean_chunk(path: Path, train_args: argparse.Namespace) -> tuple[torch.Tensor, dict[str, Any]]:
    audio, in_sr = load_audio(path)
    if in_sr != train_args.sample_rate:
        audio = AF.resample(audio, in_sr, train_args.sample_rate)
    audio = convert_channels(audio, train_args.audio_channels)
    peak = audio.abs().amax().clamp_min(1e-8)
    audio = audio / peak
    sample_size = int(round(train_args.sample_rate * train_args.seconds))
    clean, crop_metadata = pad_crop(
        audio,
        sample_size=sample_size,
        sample_rate=train_args.sample_rate,
        random_crop=False,
    )
    crop_metadata = {key: value for key, value in crop_metadata.items() if key != 'padding_mask'}
    metadata = {
        'original_sample_rate': int(in_sr),
        'target_sample_rate': int(train_args.sample_rate),
        'original_num_samples': int(audio.shape[-1]),
        **crop_metadata,
    }
    return clean.clamp(-1, 1), metadata


def build_degrader(train_args: argparse.Namespace) -> AudioDegrader:
    return AudioDegrader(
        sample_rate=train_args.sample_rate,
        audio_channels=train_args.audio_channels,
        noise_paths=train_args.noise_audio,
        rir_paths=train_args.rir_audio,
        noise_prob=train_args.noise_prob,
        reverb_prob=train_args.reverb_prob,
        reverb_loudness_match=train_args.reverb_loudness_match,
        clip_prob=train_args.clip_prob,
        lowpass_prob=train_args.lowpass_prob,
        downsample_prob=train_args.downsample_prob,
        dynamic_eq_prob=train_args.dynamic_eq_prob,
        snr_db_range=(train_args.snr_min, train_args.snr_max),
        clip_range=(train_args.clip_min, train_args.clip_max),
        lowpass_cutoffs=train_args.lowpass_cutoffs,
        downsample_rates=train_args.downsample_rates,
        max_degradations=train_args.max_degradations,
    )


def available_subsets(test_root: Path, requested: list[str] | None) -> list[str]:
    if requested:
        return requested
    return sorted(p.name for p in test_root.iterdir() if p.is_dir() and p.name not in {'clean', 'clean-cropped'})


def clean_dir_for_subset(test_root: Path, subset: str) -> Path:
    cropped = test_root / 'clean-cropped'
    if subset.endswith('-cropped') and cropped.is_dir():
        return cropped
    return test_root / 'clean'


def parse_subset_degrade_info(subset: str, degraded_path: Path) -> dict[str, Any]:
    name = subset.lower()
    info: dict[str, Any] = {'applied': [], 'subset': subset, 'degraded_path': str(degraded_path)}
    if 'noise' in name:
        info['applied'].append('noise')
        info['noise_path'] = subset
    if 'reverb' in name or 'rir' in name:
        info['applied'].append('reverb')
        info['rir_path'] = subset
    if 'clip' in name:
        info['applied'].append('clip')
        try:
            info['clip_bound'] = float(name.split('clip-', 1)[1].split('-', 1)[0])
        except Exception:
            pass
    if 'downsample' in name:
        info['applied'].append('downsample')
        digits = ''.join(ch for ch in name.split('downsample', 1)[1] if ch.isdigit())
        if digits:
            rate = int(digits)
            info['downsample_rate'] = rate * 1000 if rate < 100 else rate
    if not info['applied']:
        info['applied'].append(subset)
    return info


def make_prompt_sampler(train_args: argparse.Namespace, disabled: bool) -> DegradationPromptSampler | None:
    if disabled or train_args.no_text_prompt:
        return None
    return DegradationPromptSampler(
        library_path=train_args.prompt_library,
        prompt_dropout=train_args.prompt_dropout,
        generic_prob=train_args.prompt_generic_prob,
        alt_prompt_prob=train_args.prompt_alt_prob,
        professional_prompt_prob=train_args.prompt_professional_prob,
        scene_prompt_prob=train_args.prompt_scene_prob,
    )


def prompt_for_sample(sampler: DegradationPromptSampler | None, degrade_info: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if sampler is None:
        prompt = 'Restore the speech and make it sound clean and natural.'
        return prompt, {'prompt': prompt, 'source': 'default'}
    sample = sampler.sample(degrade_info, return_metadata=True)
    return str(sample['prompt']), sample


def load_model_and_codec(train_args: argparse.Namespace, checkpoint_path: str, device: str) -> tuple[DreamAudioEnhancer, WavTokenizerCodec, Path]:
    device_obj = torch.device(device)
    codec = WavTokenizerCodec(config_path=train_args.wavtokenizer_config, ckpt_path=train_args.wavtokenizer_ckpt, device=str(device_obj), sample_rate=train_args.codec_sample_rate, bandwidth_id=train_args.wavtokenizer_bandwidth_id)
    model = DreamAudioEnhancer(
        dream_path=train_args.dream_path,
        wavlm_path=train_args.wavlm_path,
        wavlm_sample_rate=train_args.wavlm_sample_rate,
        audio_codebook_size=train_args.audio_codebook_size,
        condition_mode=train_args.condition_mode,
        semantic_backbone=train_args.semantic_backbone,
        fusion_mode=train_args.fusion_mode,
        condition_time_mode=train_args.condition_time_mode,
        condition_rate_hz=train_args.condition_rate_hz,
        fusion_hidden_size=train_args.fusion_hidden_size,
        fusion_num_layers=train_args.fusion_num_layers,
        fusion_num_heads=train_args.fusion_num_heads,
        fusion_ffn_size=train_args.fusion_ffn_size,
        condition_dropout=train_args.condition_dropout,
        sample_rate=train_args.sample_rate,
        mel_n_fft=train_args.mel_n_fft,
        mel_hop_length=train_args.mel_hop_length,
        mel_n_mels=train_args.mel_n_mels,
        torch_dtype=torch_dtype(train_args.dtype),
        device_map=None,
    ).to(device_obj)
    freeze_for_train_mode(model, train_args.train_mode, train_args)
    if train_args.trainable_param_dtype == 'float32':
        cast_trainable_parameters(model, torch.float32)
    checkpoint, resolved = load_resume_checkpoint(checkpoint_path)
    load_trainable_state(model, checkpoint['model_trainable'])
    model.eval()
    return model, codec, resolved


def target_token_length(codec: WavTokenizerCodec, clean_path: Path) -> int:
    wav = codec.load_wav(str(clean_path))
    return int(codec.encode_wav(wav).shape[1])


@torch.inference_mode()
def restore_one(
    degraded_path: Path,
    clean_path: Path,
    output_path: Path,
    codec: WavTokenizerCodec,
    model: DreamAudioEnhancer,
    source_sample_rate: int,
    steps: int,
    temperature: float,
    prompt: str,
    return_details: bool = False,
) -> dict[str, Any] | None:
    L = target_token_length(codec, clean_path)
    wav_source, in_sr = load_audio(degraded_path)
    wav_source = convert_channels(wav_source, 1)
    wav_source = codec.convert_audio(wav_source, in_sr, source_sample_rate, 1).to(model.device)
    condition_embeds = model.encode_condition(wav_source, sample_rate=source_sample_rate, target_len=L)

    prefix = torch.cat([
        model._special_embeds(TASK_RESTORE, 1, model.device),
        model._special_embeds(TEXT_START, 1, model.device),
        model._prompt_embeds([prompt], 1, model.device)[0],
        model._special_embeds(TEXT_END, 1, model.device),
        model._special_embeds(COND_START, 1, model.device),
        condition_embeds,
        model._special_embeds(COND_END, 1, model.device),
        model._special_embeds(TGT_START, 1, model.device),
    ], dim=1)
    suffix = model._special_embeds(TGT_END, 1, model.device)
    target = torch.full((1, L), model.mask_token_id, dtype=torch.long, device=model.device)
    steps = max(1, int(steps))
    trajectory: list[dict[str, Any]] = []

    for step_idx in range(steps):
        target_embeds = model._embed_ids(target)
        inputs_embeds = torch.cat([prefix, target_embeds, suffix], dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.bool, device=model.device)
        position_ids = torch.arange(inputs_embeds.shape[1], device=model.device).unsqueeze(0)
        audio_logits, _ = model.forward_audio_logits(inputs_embeds, attention_mask, position_ids)
        audio_logits = shift_logits_for_next_token(audio_logits)
        offset = prefix.shape[1]
        audio_logits = audio_logits[:, offset:offset + L, :]
        if temperature <= 0:
            pred_codes = audio_logits.argmax(dim=-1)
            confidence = torch.softmax(audio_logits.float(), dim=-1).max(dim=-1).values[0]
        else:
            probs = torch.softmax(audio_logits.float() / temperature, dim=-1)
            pred_codes = torch.multinomial(probs.view(-1, probs.shape[-1]), num_samples=1).view(1, L)
            confidence = probs.max(dim=-1).values[0]
        pred_lm_ids = model.audio_codes_to_lm_ids(pred_codes)
        masked_indices = target.eq(model.mask_token_id)[0].nonzero(as_tuple=False).view(-1)
        if masked_indices.numel() == 0:
            break
        previous_total = int(L * step_idx / steps)
        next_total = int(L * (step_idx + 1) / steps)
        num_to_fill = max(1, next_total - previous_total)
        chosen = masked_indices[torch.topk(confidence[masked_indices], k=min(num_to_fill, masked_indices.numel())).indices]
        if return_details:
            trajectory.append({
                'step': step_idx + 1,
                'masked_before': int(masked_indices.numel()),
                'chosen_positions': chosen.detach().cpu().tolist(),
                'chosen_codes': pred_codes[0, chosen].detach().cpu().tolist(),
                'chosen_mean_confidence': float(confidence[chosen].mean().detach().cpu()),
            })
        target[0, chosen] = pred_lm_ids[0, chosen]

    if target.eq(model.mask_token_id).any():
        target_embeds = model._embed_ids(target)
        inputs_embeds = torch.cat([prefix, target_embeds, suffix], dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.bool, device=model.device)
        position_ids = torch.arange(inputs_embeds.shape[1], device=model.device).unsqueeze(0)
        audio_logits, _ = model.forward_audio_logits(inputs_embeds, attention_mask, position_ids)
        audio_logits = shift_logits_for_next_token(audio_logits)
        offset = prefix.shape[1]
        pred_lm_ids = model.audio_codes_to_lm_ids(audio_logits[:, offset:offset + L, :].argmax(dim=-1))
        mask = target.eq(model.mask_token_id)
        target[mask] = pred_lm_ids[mask]

    final_codes = model.lm_ids_to_audio_codes(target)
    restored = codec.decode_codes(final_codes).detach().cpu()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    restored_np = restored.squeeze(0).numpy()
    sf.write(output_path, restored_np.T if restored_np.ndim == 2 else restored_np, codec.sample_rate, subtype='PCM_16')
    if return_details:
        return {
            'codes': final_codes.detach().cpu(),
            'trajectory': trajectory,
        }
    return None


def read_mono_resampled(path: Path, sample_rate: int = 48000) -> np.ndarray:
    data, sr = sf.read(path, dtype='float32', always_2d=True)
    mono = data.mean(axis=1)
    if sr != sample_rate:
        mono_t = torch.from_numpy(mono).unsqueeze(0)
        mono = AF.resample(mono_t, sr, sample_rate).squeeze(0).numpy()
    return mono.astype(np.float32)


def metrics_for_pair(reference_path: Path, estimate_path: Path, sample_rate: int, include_compatibility: bool) -> dict[str, Any]:
    reference = read_mono_resampled(reference_path, sample_rate)
    estimate = read_mono_resampled(estimate_path, sample_rate)
    return calculate_metrics(reference, estimate, sample_rate=sample_rate, include_compatibility=include_compatibility)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(metrics_rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in metrics_rows:
        grouped.setdefault(f"{row['subset']}::{row['source']}", []).append(row)
    skip = {'subset', 'filename', 'source', 'key'}
    metric_names = sorted({k for row in metrics_rows for k, v in row.items() if k not in skip and isinstance(v, (int, float)) and math.isfinite(float(v))})
    out: dict[str, Any] = {'metric_names': metric_names, 'groups': {}}
    for key, rows in grouped.items():
        means = {}
        for name in metric_names:
            values = [float(row[name]) for row in rows if isinstance(row.get(name), (int, float)) and math.isfinite(float(row[name]))]
            if values:
                means[name] = mean(values)
        out['groups'][key] = {'count': len(rows), 'mean': means}
    return out


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    set_seed(args.seed)
    train_args = load_train_args(args.config)
    test_root = Path(args.test_root).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_audio = output_dir / 'audio'
    output_dir.mkdir(parents=True, exist_ok=True)
    subsets = available_subsets(test_root, args.subsets)
    sampler = make_prompt_sampler(train_args, disabled=args.no_text_prompt)

    checkpoint_resolved = None
    model = None
    codec = None
    if not args.write_degraded_metrics_only:
        print(f'loading model and codec from {args.checkpoint}', flush=True)
        model, codec, checkpoint_resolved = load_model_and_codec(train_args, args.checkpoint, args.device)
        print(f'loaded checkpoint: {checkpoint_resolved}', flush=True)

    manifest_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    total_start = time.time()
    if is_metadata_wavs_dataset(test_root):
        subset = 'online-degrade'
        metadata_rows = load_metadata_rows(test_root)
        if args.limit and args.limit > 0:
            metadata_rows = metadata_rows[:args.limit]
        degrader = build_degrader(train_args)
        print(
            f'metadata+wavs dataset={test_root} rows={len(metadata_rows)} '
            f'noise_files={len(degrader.noise_files)} rir_files={len(degrader.rir_files)}',
            flush=True,
        )
        for index, metadata_row in enumerate(metadata_rows, start=1):
            filename = metadata_row.get('wav') or ''
            if not filename:
                continue
            source_path = test_root / 'wavs' / filename
            if not source_path.is_file():
                print(f'  skip missing wav: {source_path}', flush=True)
                continue
            row_key = f'{subset}/{filename}'
            sample_seed = stable_sample_seed(args.seed, row_key)
            random.seed(sample_seed)
            np.random.seed(sample_seed % (2**32))
            torch.manual_seed(sample_seed)

            safe_stem = Path(filename).stem
            sample_dir = output_audio / subset
            clean_path = sample_dir / f'{safe_stem}_clean.wav'
            degraded_path = sample_dir / f'{safe_stem}_degraded.wav'
            restored_path = sample_dir / f'{safe_stem}_restored.wav'
            sample_start = time.time()

            clean, crop_metadata = prepare_clean_chunk(source_path, train_args)
            degraded, degrade_info = degrader(clean, return_info=True)
            degrade_info['source_path'] = str(source_path)
            degrade_info['sample_seed'] = sample_seed
            save_wave(clean_path, clean, train_args.sample_rate)
            save_wave(degraded_path, degraded, train_args.sample_rate)
            prompt, prompt_metadata = prompt_for_sample(sampler, degrade_info)

            if model is not None and codec is not None:
                if not (args.skip_existing and restored_path.exists()):
                    restore_one(degraded_path, clean_path, restored_path, codec, model, train_args.sample_rate, args.steps, args.temperature, prompt)
            restored_exists = restored_path.exists()

            manifest_rows.append({
                'key': row_key,
                'subset': subset,
                'filename': filename,
                'clean_path': str(clean_path),
                'degraded_path': str(degraded_path),
                'restored_path': str(restored_path) if restored_exists else '',
                'prompt': prompt,
                'prompt_metadata': prompt_metadata,
                'degrade_info': degrade_info,
                'clean_source': str(source_path),
                'source_metadata': metadata_row,
                'crop_metadata': crop_metadata,
                'checkpoint': str(checkpoint_resolved or args.checkpoint),
                'steps': args.steps,
                'temperature': args.temperature,
            })
            for source, estimate_path in [('degraded', degraded_path), ('restored', restored_path)]:
                if source == 'restored' and not restored_exists:
                    continue
                try:
                    metrics = metrics_for_pair(clean_path, estimate_path, train_args.sample_rate, args.include_compatibility)
                except Exception as exc:
                    metrics = {'metric_error': str(exc)}
                metric_rows.append({'key': row_key, 'subset': subset, 'filename': filename, 'source': source, **metrics})
            print(f'  {subset} {index}/{len(metadata_rows)} {filename} elapsed={time.time() - sample_start:.1f}s', flush=True)
            write_jsonl(output_dir / 'manifest.jsonl', manifest_rows)
            write_metrics_csv(output_dir / 'metrics.csv', metric_rows)
            (output_dir / 'summary.json').write_text(json.dumps(summarize(metric_rows), ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')

        metadata = {
            'config': args.config,
            'checkpoint': str(checkpoint_resolved or args.checkpoint),
            'test_root': str(test_root),
            'dataset_mode': 'metadata_wavs_online_degrade',
            'output_dir': str(output_dir),
            'subsets': [subset],
            'limit': args.limit,
            'steps': args.steps,
            'temperature': args.temperature,
            'sample_rate': train_args.sample_rate,
            'codec_sample_rate': train_args.codec_sample_rate,
            'seconds': train_args.seconds,
            'elapsed_sec': time.time() - total_start,
        }
        (output_dir / 'eval_config.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
        write_jsonl(output_dir / 'manifest.jsonl', manifest_rows)
        write_metrics_csv(output_dir / 'metrics.csv', metric_rows)
        (output_dir / 'summary.json').write_text(json.dumps(summarize(metric_rows), ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
        print(f'done: {output_dir}', flush=True)
        return
    for subset in subsets:
        degraded_dir = test_root / subset
        clean_dir = clean_dir_for_subset(test_root, subset)
        if not degraded_dir.is_dir() or not clean_dir.is_dir():
            print(f'skip missing subset={subset} degraded={degraded_dir} clean={clean_dir}', flush=True)
            continue
        degraded_files = audio_files(degraded_dir)
        clean_names = {p.name for p in audio_files(clean_dir)}
        names = [p.name for p in degraded_files if p.name in clean_names]
        if args.limit and args.limit > 0:
            names = names[:args.limit]
        print(f'subset={subset} files={len(names)} clean={clean_dir.name}', flush=True)
        for index, filename in enumerate(names, start=1):
            clean_path = clean_dir / filename
            degraded_path = degraded_dir / filename
            restored_path = output_audio / subset / f'{Path(filename).stem}_restored.wav'
            degrade_info = parse_subset_degrade_info(subset, degraded_path)
            prompt, prompt_metadata = prompt_for_sample(sampler, degrade_info)
            row_key = f'{subset}/{filename}'
            sample_start = time.time()
            if model is not None and codec is not None:
                if not (args.skip_existing and restored_path.exists()):
                    restore_one(degraded_path, clean_path, restored_path, codec, model, train_args.sample_rate, args.steps, args.temperature, prompt)
            restored_exists = restored_path.exists()
            manifest_rows.append({
                'key': row_key,
                'subset': subset,
                'filename': filename,
                'clean_path': str(clean_path),
                'degraded_path': str(degraded_path),
                'restored_path': str(restored_path) if restored_exists else '',
                'prompt': prompt,
                'prompt_metadata': prompt_metadata,
                'degrade_info': degrade_info,
                'clean_source': clean_dir.name,
                'checkpoint': str(checkpoint_resolved or args.checkpoint),
                'steps': args.steps,
                'temperature': args.temperature,
            })
            for source, estimate_path in [('degraded', degraded_path), ('restored', restored_path)]:
                if source == 'restored' and not restored_exists:
                    continue
                try:
                    metrics = metrics_for_pair(clean_path, estimate_path, train_args.sample_rate, args.include_compatibility)
                except Exception as exc:
                    metrics = {'metric_error': str(exc)}
                metric_rows.append({'key': row_key, 'subset': subset, 'filename': filename, 'source': source, **metrics})
            print(f'  {subset} {index}/{len(names)} {filename} elapsed={time.time() - sample_start:.1f}s', flush=True)
            write_jsonl(output_dir / 'manifest.jsonl', manifest_rows)
            write_metrics_csv(output_dir / 'metrics.csv', metric_rows)
            (output_dir / 'summary.json').write_text(json.dumps(summarize(metric_rows), ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')

    metadata = {
        'config': args.config,
        'checkpoint': str(checkpoint_resolved or args.checkpoint),
        'test_root': str(test_root),
        'output_dir': str(output_dir),
        'subsets': subsets,
        'limit': args.limit,
        'steps': args.steps,
        'temperature': args.temperature,
        'sample_rate': train_args.sample_rate,
        'codec_sample_rate': train_args.codec_sample_rate,
        'elapsed_sec': time.time() - total_start,
    }
    (output_dir / 'eval_config.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    write_jsonl(output_dir / 'manifest.jsonl', manifest_rows)
    write_metrics_csv(output_dir / 'metrics.csv', metric_rows)
    (output_dir / 'summary.json').write_text(json.dumps(summarize(metric_rows), ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    print(f'done: {output_dir}', flush=True)


if __name__ == '__main__':
    main()
