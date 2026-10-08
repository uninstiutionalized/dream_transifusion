"""Resolved, checkpointed configuration for the independent Transfusion pipeline."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
USER_ROOT = ROOT.parent
DEFAULTS = {
    'seed': 42,
    'training_stage': 0,  # 0: historical single-stage experiment; 1/2: curriculum.
    'qwen_path': str(USER_ROOT / 'WORK/qwen/Qwen3-0.6B-Base'),
    'whisper_path': str(ROOT / 'ckpts/whisper/large-v3.pt'),
    's3_path': '/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/src/S3Tokenizer/s3tokenizer/ckpts',
    'vocoder_path': '/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x',
    'sense_src': str(ROOT / 'third_party/sense'),
    'output_dir': str(ROOT / 'runs/transfusion_qwen3_06b'),
    'data': {
        'loader': 'frame_pairs',
        'config': str(ROOT / 'configs/data/emilia_mls_transfusion_lang721.yaml'),
        'degradation': str(ROOT / 'configs/degradation/v2_stage1_balanced.yaml'),
        'sample_rate': 24000, 'seconds': 10.0, 'variable_length': True,
        'min_original_sample_rate': 0, 'samples_per_epoch': 100000,
        'batch_size': 2, 'num_workers': 2,
        'batching': 'dynamic_frames',
        'duration_index': str(ROOT / 'configs/duration_index/transfusion_lang721/index.json'),
        'sort_window_batches': 256,
    },
    'batch': {'frames_per_rank': 76800, 'max_samples': 128, 'max_seconds': 30.0,
              'window_samples': 65536, 'reference_world_size': 8,
              # Read historical snapshots, but current training rejects splitting.
              'micro_frames': 0, 'micro_max_samples': 0},
    'model': {
        'codebook_size': 4096, 'mel_dim': 100, 'use_noisy_mel': True,
        # Omitted in historical YAML/checkpoints: retain their original layout.
        # New prefix experiments explicitly select 'prefix' in their config.
        'noisy_mel_layout': 'concat',
        'semantic_fm_grad': True,
        'semantic_mode': 'lora', 'acoustic_mode': 'full',
        'lora_rank': 64, 'lora_alpha': 128, 'lora_dropout': 0.05,
        'gradient_checkpointing': True,
        'attention_backend': 'sdpa', 'fused_kernels': False,
    },
    'conditioning': {'pred_condition_prob': 0.2, 'cond_drop_prob': 0.2},
    'optim': {
        'schedule_start_update': 0,
        'semantic_lr': 5e-5, 'acoustic_lr': 1e-4,
        'semantic_warmup': 1000, 'acoustic_warmup': 1000,
        'max_updates': 20000, 'min_lr_ratio': 0.1,
        'weight_decay': 0.01, 'grad_accumulation': 1, 'max_grad_norm': 1.0,
        'ntp_weight': 1.0, 'fm_weight': 1.0, 'mixed_precision': 'bf16',
    },
    'runtime': {'cpu_threads': 4, 'save_every': 1000, 'log_every': 1,
                'valid_every': 1000, 'valid_batches': 2},
    'wandb': {'enabled': True, 'project': 'Dream-GSR-Transfusion', 'mode': 'offline'},
    'inference': {'steps': 8, 'cfg_strength': 0.5, 'temperature': 0.0,
                  'token_length_slack': 1.2, 'chunk_seconds': 10.0,
                  'overlap_seconds': 1.0},
}


def merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key not in base:
            raise ValueError(f'Unknown configuration key: {key}')
        result[key] = merge(base[key], value) if isinstance(base[key], dict) else value
    return result


def validate(cfg):
    stage = cfg['training_stage']
    offset = cfg['optim']['schedule_start_update']
    if type(stage) is not int or stage not in (0, 1, 2):
        raise ValueError('training_stage must be 0, 1, or 2')
    if type(offset) is not int or not 0 <= offset < cfg['optim']['max_updates']:
        raise ValueError('schedule_start_update must be an integer below max_updates')
    if stage == 1 and offset != 0 or stage == 2 and offset <= 0:
        raise ValueError('Stage 1 starts at zero; Stage 2 requires a positive schedule_start_update')
    if cfg['data']['loader'] not in ('sense', 'legacy_pairs', 'frame_pairs'):
        raise ValueError('Unknown data.loader')
    if cfg['data']['loader'] == 'legacy_pairs' and cfg['data']['min_original_sample_rate'] != 0:
        raise ValueError('legacy_pairs accepts mixed rates; set min_original_sample_rate: 0')
    data = cfg['data']
    if data['batching'] not in ('random', 'duration_sorted', 'dynamic_frames'):
        raise ValueError('Unknown data.batching')
    if data['batching'] == 'dynamic_frames':
        import math
        batch = cfg['batch']
        if data['loader'] != 'frame_pairs' or not data['duration_index']:
            raise ValueError('dynamic_frames requires frame_pairs and a duration index')
        for key in ('frames_per_rank', 'max_samples', 'window_samples', 'reference_world_size'):
            if type(batch[key]) is not int or batch[key] <= 0:
                raise ValueError(f'batch.{key} must be a positive integer')
        if (not 0 < batch['max_seconds'] <= 30 or
                batch['frames_per_rank'] < math.ceil(batch['max_seconds'] * 24000 / 256) or
                batch['window_samples'] % batch['reference_world_size']):
            raise ValueError('Invalid frame budget, duration or reference world size')
        if any(type(batch[k]) is not int or batch[k] < 0 for k in ('micro_frames', 'micro_max_samples')):
            raise ValueError('Historical microbatch fields must be nonnegative integers')
        if cfg['optim']['grad_accumulation'] != 1:
            raise ValueError('Frame batching controls accumulation; optim.grad_accumulation must be 1')
    if cfg['wandb']['mode'] != 'offline':
        raise ValueError('This training workflow records W&B offline')
    if type(data['sort_window_batches']) is not int or data['sort_window_batches'] < 1:
        raise ValueError('sort_window_batches must be a positive integer')
    if data['batching'] == 'duration_sorted':
        if data['loader'] != 'legacy_pairs' or not data['variable_length'] or not data['duration_index']:
            raise ValueError('duration_sorted requires legacy_pairs, variable_length and duration_index')
    if cfg['model'].get('noisy_mel_layout', 'concat') not in ('concat', 'prefix'):
        raise ValueError('noisy_mel_layout must be concat or prefix')
    if not isinstance(cfg['model']['use_noisy_mel'], bool):
        raise ValueError('use_noisy_mel must be a boolean')
    if not isinstance(cfg['model'].get('semantic_fm_grad', False), bool):
        raise ValueError('semantic_fm_grad must be a boolean')
    if cfg['model'].get('attention_backend', 'sdpa') not in ('sdpa', 'flash'):
        raise ValueError('attention_backend must be sdpa or flash')
    if not isinstance(cfg['model'].get('fused_kernels', False), bool):
        raise ValueError('fused_kernels must be a boolean')
    p = cfg['conditioning']
    a, b = float(p['pred_condition_prob']), float(p['cond_drop_prob'])
    if not (0 <= a <= 1 and 0 <= b <= 1 and a + b <= 1):
        raise ValueError('Condition probabilities must be in [0,1] with sum <= 1')
    for branch in ('semantic', 'acoustic'):
        if cfg['model'][branch + '_mode'] not in ('lora', 'full'):
            raise ValueError(f'{branch}_mode must be lora or full')
        if cfg['optim'][branch + '_lr'] <= 0 or cfg['optim'][branch + '_warmup'] < 0:
            raise ValueError('Learning rates must be positive; warmup must be nonnegative')
    if cfg['data']['sample_rate'] != 24000 or cfg['model']['mel_dim'] != 100:
        raise ValueError('The production frontend/vocoder requires 24 kHz, 100-band Mel')
    if cfg['model']['codebook_size'] != 4096:
        raise ValueError('S3 v1 requires a 4096-code vocabulary')
    for value in (cfg['data']['batch_size'], cfg['data']['seconds'],
                  cfg['optim']['max_updates'], cfg['optim']['grad_accumulation'],
                  cfg['runtime']['cpu_threads'], cfg['runtime']['save_every'],
                  cfg['inference']['steps'], cfg['model']['lora_rank']):
        if value <= 0:
            raise ValueError('Batch, duration, steps, accumulation, threads and rank must be positive')
    if cfg['optim']['mixed_precision'] not in ('bf16', 'no'):
        raise ValueError('Supported mixed precision: bf16 or no')
    if cfg['runtime']['log_every'] < 1 or cfg['runtime']['valid_batches'] < 1 or cfg['runtime']['valid_every'] < 0:
        raise ValueError('Invalid logging/validation interval or validation batch count')
    if cfg['data']['num_workers'] < 0 or cfg['data']['samples_per_epoch'] < cfg['data']['batch_size']:
        raise ValueError('Invalid data worker count or epoch smaller than one batch')
    if cfg['inference']['cfg_strength'] < 0 or cfg['inference']['token_length_slack'] <= 0:
        raise ValueError('CFG strength must be nonnegative and token length slack positive')
    if not 0 <= cfg['model']['lora_dropout'] < 1:
        raise ValueError('LoRA dropout must be in [0,1)')
    if min(cfg['optim']['ntp_weight'], cfg['optim']['fm_weight']) < 0:
        raise ValueError('Loss weights must be nonnegative')
    if not 0 <= cfg['inference']['overlap_seconds'] < cfg['inference']['chunk_seconds']:
        raise ValueError('Overlap must be nonnegative and shorter than a chunk')
    return cfg


def load_config(path=None, _chain=()):
    base = DEFAULTS
    if path is None:
        supplied = {}
    else:
        path = Path(path)
        supplied = (json.loads(path.read_text()) if path.suffix == '.json'
                    else yaml.safe_load(path.read_text())) or {}
    if path is not None:
        path = Path(path).resolve()
        if path in _chain:
            raise ValueError(f'Configuration inheritance cycle: {path}')
        parent = supplied.pop('extends', None)
        if parent:
            base = load_config(path.parent / parent, (*_chain, path))
        # Historical saved configs predate joint FM gradients. Never silently
        # change their training objective when loaded for reproduction/resume.
        else:
            supplied.setdefault('model', {}).setdefault('semantic_fm_grad', False)
    return validate(merge(base, supplied))


def validate_training_resume(cfg, saved=None, update=0):
    """Permit a completed Stage 1 -> Stage 2 transition or a same-stage resume."""
    stage, offset = cfg['training_stage'], cfg['optim']['schedule_start_update']
    if saved is None:
        if stage == 2 or offset:
            raise ValueError('Stage 2 requires --resume from its Stage 1 boundary or a Stage 2 checkpoint')
        return
    old = copy.deepcopy(saved)
    old['model'].setdefault('noisy_mel_layout', 'concat')
    old['model'].setdefault('semantic_fm_grad', False)
    old['model'].setdefault('attention_backend', 'sdpa')
    old['model'].setdefault('fused_kernels', False)
    for key in ('model', 'conditioning'):
        if old[key] != cfg[key]:
            raise ValueError(f'Resume configuration mismatch: {key}')
    if not offset <= update <= cfg['optim']['max_updates']:
        raise ValueError('Resume update is outside the configured training stage')
    if not stage:
        return
    for key in ('qwen_path', 'whisper_path', 's3_path'):
        if old[key] != cfg[key]:
            raise ValueError(f'Curriculum resume changed frozen base/frontend: {key}')
    previous_stage = old.get('training_stage', 0)
    transition = previous_stage == 1 and stage == 2
    if transition:
        if update != offset or old['optim']['max_updates'] != offset:
            raise ValueError('Stage 2 must start at the completed Stage 1 boundary')
    elif previous_stage != stage:
        raise ValueError(f'Invalid training stage transition: {previous_stage} -> {stage}')
    else:
        keys = ('schedule_start_update', 'max_updates', 'semantic_lr', 'acoustic_lr',
                'semantic_warmup', 'acoustic_warmup', 'min_lr_ratio')
        if any(old['optim'].get(key, 0) != cfg['optim'][key] for key in keys):
            raise ValueError('Same-stage resume must preserve learning-rate schedule semantics')
        if old['data']['degradation'] != cfg['data']['degradation']:
            raise ValueError('Same-stage resume must preserve degradation policy')
    for key in ('config', 'loader', 'sample_rate', 'min_original_sample_rate'):
        if old['data'].get(key) != cfg['data'][key]:
            raise ValueError(f'Curriculum resume changed data.{key}')
    for key in ('batching', 'duration_index', 'sort_window_batches'):
        if old['data'].get(key, DEFAULTS['data'][key]) != cfg['data'][key]:
            raise ValueError(f'Curriculum resume changed data.{key}')
    if cfg['data']['batching'] == 'dynamic_frames':
        if old.get('batch') != cfg['batch'] or old['seed'] != cfg['seed']:
            raise ValueError('Curriculum resume changed frame sampling or microbatch settings')


def qwen_spec(path):
    from .layers import QwenSpec
    content = json.loads((Path(path) / 'config.json').read_text())
    return QwenSpec(**{key: content[key] for key in QwenSpec.__dataclass_fields__ if key in content})
