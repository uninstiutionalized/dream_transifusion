"""Resolved, checkpointed configuration for the independent Transfusion pipeline."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
USER_ROOT = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu')
DEFAULTS = {
    'seed': 42,
    # Filled by the training entry point after the user selects one of the
    # two approved curricula.  None keeps historical config files loadable.
    'step_plan': None,
    'training_stage': 0,  # 0: historical single-stage experiment; 1/2: curriculum.
    'qwen_path': str(USER_ROOT / 'llm/Qwen3-0.6B-Base'),
    # Dream-v0-7B is loaded only when model.semantic_architecture is
    # ``dream7b``.  Keeping the path beside qwen_path makes both historical
    # families independently reproducible.
    'dream_path': str(USER_ROOT / 'checkpoints/models/Dream-v0-Instruct-7B'),
    'ctc_path': str(USER_ROOT / 'checkpoints/omniASR-CTC-300M-v2'),
    'whisper_path': str(USER_ROOT / 'checkpoints/whisper/large-v3.pt'),
    's3_path': str(USER_ROOT / 'checkpoints/s3tokenizer'),
    'vocoder_path': str(USER_ROOT / 'checkpoints/bigvgan_v2_24khz_100band_256x'),
    'sense_src': str(ROOT.parent / 'SenSE/src'),
    'output_dir': str(ROOT / 'runs/transfusion_qwen3_06b'),
    'data': {
        'loader': 'sense',
        'config': str(ROOT / 'runs/sense_cfm_data_index/data_clean24k_indexed.yaml'),
        'degradation': str(ROOT / 'configs/sense_cfm_ascend/v2_unified.yaml'),
        'sample_rate': 24000, 'seconds': 10.0, 'variable_length': True,
        'min_original_sample_rate': 24000, 'samples_per_epoch': 100000,
        'batch_size': 2, 'num_workers': 2,
        'batching': 'random', 'duration_index': None, 'sort_window_batches': 256,
        # All current Ascend training/inference uses the shared NPU spectral
        # frontend.  CPU remains available only when a parity/debug caller
        # explicitly sets data.spectral_device=cpu.
        'spectral_device': 'npu',
    },
    'batch': {'frames_per_rank': 76800, 'max_samples': 128, 'max_seconds': 10.0,
              'window_samples': 65536, 'reference_world_size': 8,
              # Read historical snapshots, but current training rejects splitting.
              'micro_frames': 0, 'micro_max_samples': 0},
    'model': {
        'codebook_size': 4096, 'mel_dim': 100, 'use_noisy_mel': True,
        # Omitted in historical YAML/checkpoints: retain their original layout.
        # New prefix experiments explicitly select 'prefix' in their config.
        'noisy_mel_layout': 'concat',
        'semantic_fm_grad': True,
        # Dream experiments choose either the final masked latent or a
        # differentiable re-encoding of predicted S3 ids. ``gt_clean`` keeps
        # historical Qwen/Transfusion checkpoints reproducible.
        'semantic_fm_conditioning': 'gt_clean',
        'semantic_mode': 'lora', 'acoustic_mode': 'full',
        'lora_rank': 64, 'lora_alpha': 128, 'lora_dropout': 0.05,
        # Optional PEFT LoRA-only initialization from the historical TIMUSE
        # Dream-7B run.  The Transfusion loader imports only Dream layer
        # adapters; its condition/audio heads are intentionally unrelated.
        'timuse_lora_path': None,
        'gradient_checkpointing': True,
        # Native/Dream probes may keep recomputation on the acoustic branch
        # while retaining the semantic graph for the FM gradient.  When these
        # are omitted they inherit the historical shared setting above.
        'semantic_gradient_checkpointing': None,
        'acoustic_gradient_checkpointing': None,
        # Pack valid rows into CANN TND FlashAttention; false reproduces the
        # dense-mask implementation for controlled comparisons.
        'varlen_attention': True,
        'a800_fast_path': False,
        # Dream DLM batches with no padding do not need a materialized B1SS
        # mask; keep this opt-in for controlled Ascend timing experiments.
        'dream_skip_full_mask': False,
        # ``qwen`` is the frozen historical architecture.  ``dream7b`` uses
        # Dream's native 3584/28/28Q/4KV semantic backbone and the acoustic
        # specification below.
        'semantic_architecture': 'qwen',
        # NativeLatentCFM keeps the original SenSE DiT and replaces only its
        # discrete text embedding with a projected Native DLM latent stream.
        'cfm_dim': 1024,
        'cfm_depth': 22,
        'cfm_heads': 16,
        'cfm_ff_mult': 2,
        'cfm_text_dim': 512,
        'cfm_conv_layers': 4,
        'cfm_checkpoint_activations': True,
        'latent_projector_hidden_size': 768,
        'ctc_hidden_size': 1024,
        'ctc_condition_source': 'noisy',
        'acoustic_hidden_size': 1024,
        'acoustic_intermediate_size': 3072,
        'acoustic_num_hidden_layers': 28,
        'acoustic_num_attention_heads': 16,
        'acoustic_num_key_value_heads': 4,
        'acoustic_head_dim': 128,
        'acoustic_rope_theta': 1000000.0,
        'acoustic_max_position_embeddings': 32768,
        # Dream-style masked diffusion language modeling for the semantic
        # S3 stream.  These match the existing Dream DLM training defaults.
        'semantic_mask_ratio_min': 0.15,
        'semantic_mask_ratio_max': 0.95,
        'semantic_mask_ratio_schedule': 'cosine',
        'semantic_mask_pattern': 'mixed',
        'semantic_span_mask_min': 5,
        'semantic_span_mask_max': 50,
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
    'runtime': {'cpu_threads': 4, 'save_every': 1000, 'log_every': 1, 'tensorboard_every': 1,
                'valid_every': 1000, 'valid_batches': 2,
                # Let DDP expose gradients as views into its communication
                # buckets after the first reduction, avoiding a second full
                # FP32 gradient allocation.
                'gradient_as_bucket_view': True},
    'wandb': {'enabled': True, 'project': 'Dream-GSR-Transfusion', 'mode': 'offline'},
    'inference': {'steps': 8, 'semantic_steps': 2, 'cfg_strength': 0.5, 'temperature': 0.0,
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
    if cfg.get('step_plan') not in (None, '20k_40k', '30k_60k'):
        raise ValueError('step_plan must be 20k_40k, 30k_60k, or null')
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
    if data['spectral_device'] not in ('cpu', 'npu'):
        raise ValueError('data.spectral_device must be cpu or npu')
    if data['batching'] not in ('random', 'duration_sorted', 'dynamic_frames'):
        raise ValueError('Unknown data.batching')
    if data['batching'] == 'dynamic_frames':
        import math
        batch = cfg['batch']
        if data['loader'] != 'frame_pairs' or not data['duration_index']:
            raise ValueError('dynamic_frames requires frame_pairs and a duration index')
        if not 0 < data['seconds'] <= 10:
            raise ValueError('dynamic_frames training chunks are capped at 10 seconds')
        for key in ('frames_per_rank', 'max_samples', 'window_samples', 'reference_world_size'):
            if type(batch[key]) is not int or batch[key] <= 0:
                raise ValueError(f'batch.{key} must be a positive integer')
        if (not 0 < batch['max_seconds'] <= 10 or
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
    conditioning = cfg['model'].get('semantic_fm_conditioning', 'gt_clean')
    if conditioning not in ('gt_clean', 'dlm_latent', 'predicted_token_kv', 'ctc_latent'):
        raise ValueError('Unknown model.semantic_fm_conditioning')
    architecture = cfg['model'].get('semantic_architecture', 'qwen')
    if architecture not in ('qwen', 'dream7b', 'native', 'native_latent_cfm', 'ctc_latent_cfm'):
        raise ValueError(
            'model.semantic_architecture must be qwen, dream7b, native, native_latent_cfm, or ctc_latent_cfm'
        )
    if architecture in ('dream7b', 'native', 'native_latent_cfm'):
        acoustic = cfg['model']
        for key in ('acoustic_hidden_size', 'acoustic_intermediate_size',
                    'acoustic_num_hidden_layers', 'acoustic_num_attention_heads',
                    'acoustic_num_key_value_heads', 'acoustic_head_dim',
                    'acoustic_max_position_embeddings'):
            if type(acoustic[key]) is not int or acoustic[key] <= 0:
                raise ValueError(f'model.{key} must be a positive integer')
        if acoustic['acoustic_num_attention_heads'] % acoustic['acoustic_num_key_value_heads']:
            raise ValueError('Acoustic attention heads must be divisible by KV heads')
        # The attention concatenation is projected back with o_proj.  Therefore
        # hidden_size may be smaller than Q_heads * head_dim (the production
        # 1024-hidden / 16x128 acoustic branch intentionally is).
    if architecture == 'native_latent_cfm':
        for key in ('cfm_dim', 'cfm_depth', 'cfm_heads', 'cfm_ff_mult',
                    'cfm_text_dim', 'cfm_conv_layers',
                    'latent_projector_hidden_size'):
            if type(cfg['model'][key]) is not int or cfg['model'][key] <= 0:
                raise ValueError(f'model.{key} must be a positive integer')
        if cfg['model']['cfm_text_dim'] != 512:
            raise ValueError('native_latent_cfm must preserve SenSE text_dim=512')
        if cfg['model']['cfm_heads'] <= 0:
            raise ValueError('native_latent_cfm cfm_heads must be positive')
    if architecture == 'ctc_latent_cfm':
        if cfg['model'].get('ctc_condition_source', 'noisy') not in ('noisy', 'clean'):
            raise ValueError('model.ctc_condition_source must be noisy or clean')
        if conditioning != 'ctc_latent':
            raise ValueError('ctc_latent_cfm requires model.semantic_fm_conditioning=ctc_latent')
        if cfg['conditioning']['pred_condition_prob'] != 0:
            raise ValueError('ctc_latent_cfm does not support predicted semantic tokens')
        for key in ('cfm_dim', 'cfm_depth', 'cfm_heads', 'cfm_ff_mult',
                    'cfm_text_dim', 'cfm_conv_layers',
                    'latent_projector_hidden_size'):
            if type(cfg['model'][key]) is not int or cfg['model'][key] <= 0:
                raise ValueError(f'model.{key} must be a positive integer')
        if type(cfg['model'].get('ctc_hidden_size', 1024)) is not int or cfg['model'].get('ctc_hidden_size', 1024) <= 0:
            raise ValueError('model.ctc_hidden_size must be a positive integer')
        if cfg['model']['cfm_text_dim'] != 512:
            raise ValueError('ctc_latent_cfm must preserve SenSE text_dim=512')
    elif conditioning == 'ctc_latent':
        raise ValueError('model.semantic_fm_conditioning=ctc_latent requires ctc_latent_cfm')
    elif conditioning != 'gt_clean':
        raise ValueError('DLM semantic FM conditioning requires a masked semantic architecture')
    timuse_lora_path = cfg['model'].get('timuse_lora_path')
    if timuse_lora_path is not None:
        if architecture != 'dream7b':
            raise ValueError('model.timuse_lora_path requires model.semantic_architecture=dream7b')
        if cfg['model']['semantic_mode'] not in ('lora', 'frozen'):
            raise ValueError(
                'model.timuse_lora_path requires model.semantic_mode=lora or frozen'
            )
        if not isinstance(timuse_lora_path, str) or not timuse_lora_path:
            raise ValueError('model.timuse_lora_path must be a nonempty path or null')
    ratio_min = float(cfg['model']['semantic_mask_ratio_min'])
    ratio_max = float(cfg['model']['semantic_mask_ratio_max'])
    if not 0.0 <= ratio_min <= ratio_max <= 1.0:
        raise ValueError('semantic DLM mask ratios must satisfy 0 <= min <= max <= 1')
    if cfg['model']['semantic_mask_ratio_schedule'] not in ('uniform', 'cosine'):
        raise ValueError('Unknown semantic_mask_ratio_schedule')
    if cfg['model']['semantic_mask_pattern'] not in ('random', 'span', 'mixed'):
        raise ValueError('Unknown semantic_mask_pattern')
    if (type(cfg['model']['semantic_span_mask_min']) is not int or
            type(cfg['model']['semantic_span_mask_max']) is not int or
            cfg['model']['semantic_span_mask_min'] < 1 or
            cfg['model']['semantic_span_mask_max'] < cfg['model']['semantic_span_mask_min']):
        raise ValueError('Invalid semantic DLM span mask range')
    if not isinstance(cfg['model'].get('varlen_attention', True), bool):
        raise ValueError('varlen_attention must be a boolean')
    if not isinstance(cfg['model'].get('a800_fast_path', False), bool):
        raise ValueError('a800_fast_path must be a boolean')
    if not isinstance(cfg['model'].get('dream_skip_full_mask', False), bool):
        raise ValueError('dream_skip_full_mask must be a boolean')
    for key in ('semantic_gradient_checkpointing', 'acoustic_gradient_checkpointing'):
        value = cfg['model'].get(key)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f'model.{key} must be a boolean or null')
    if cfg['model']['a800_fast_path'] and not cfg['model']['varlen_attention']:
        raise ValueError('a800_fast_path requires varlen_attention')
    p = cfg['conditioning']
    a, b = float(p['pred_condition_prob']), float(p['cond_drop_prob'])
    if not (0 <= a <= 1 and 0 <= b <= 1 and a + b <= 1):
        raise ValueError('Condition probabilities must be in [0,1] with sum <= 1')
    for branch in ('semantic', 'acoustic'):
        allowed_modes = ('lora', 'full', 'frozen') if branch == 'semantic' else ('lora', 'full')
        if cfg['model'][branch + '_mode'] not in allowed_modes:
            raise ValueError(f'{branch}_mode must be one of {allowed_modes}')
        if cfg['optim'][branch + '_lr'] <= 0 or cfg['optim'][branch + '_warmup'] < 0:
            raise ValueError('Learning rates must be positive; warmup must be nonnegative')
    if cfg['data']['sample_rate'] != 24000 or cfg['model']['mel_dim'] != 100:
        raise ValueError('The production frontend/vocoder requires 24 kHz, 100-band Mel')
    if cfg['model']['codebook_size'] != 4096:
        raise ValueError('S3 v1 requires a 4096-code vocabulary')
    for value in (cfg['data']['batch_size'], cfg['data']['seconds'],
                  cfg['optim']['max_updates'], cfg['optim']['grad_accumulation'],
                  cfg['runtime']['cpu_threads'], cfg['runtime']['save_every'],
                  cfg['inference']['steps'], cfg['inference'].get('semantic_steps', 2),
                  cfg['model']['lora_rank']):
        if value <= 0:
            raise ValueError('Batch, duration, steps, accumulation, threads and rank must be positive')
    if cfg['optim']['mixed_precision'] not in ('bf16', 'no'):
        raise ValueError('Supported mixed precision: bf16 or no')
    if cfg['runtime']['log_every'] < 1 or cfg['runtime']['valid_batches'] < 1 or cfg['runtime']['valid_every'] < 0:
        raise ValueError('Invalid logging/validation interval or validation batch count')
    if type(cfg['runtime']['tensorboard_every']) is not int or cfg['runtime']['tensorboard_every'] < 1:
        raise ValueError('runtime.tensorboard_every must be a positive integer')
    if not isinstance(cfg['runtime'].get('gradient_as_bucket_view', True), bool):
        raise ValueError('runtime.gradient_as_bucket_view must be a boolean')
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
    old.setdefault('step_plan', None)
    if old['step_plan'] is not None and cfg.get('step_plan') is not None:
        if old['step_plan'] != cfg['step_plan']:
            raise ValueError('Curriculum resume changed training step plan')
    for key, value in DEFAULTS['model'].items():
        old['model'].setdefault(key, copy.deepcopy(value))
    old.setdefault('dream_path', cfg.get('dream_path'))
    old['model'].setdefault('noisy_mel_layout', 'concat')
    old['model'].setdefault('semantic_fm_grad', False)
    old['model'].setdefault('a800_fast_path', False)
    old['model'].setdefault('semantic_architecture', 'qwen')
    for key in ('model', 'conditioning'):
        if old[key] != cfg[key]:
            raise ValueError(f'Resume configuration mismatch: {key}')
    if not offset <= update <= cfg['optim']['max_updates']:
        raise ValueError('Resume update is outside the configured training stage')
    if not stage:
        return
    for key in ('qwen_path', 'dream_path', 'whisper_path', 's3_path'):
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
        keys = ('schedule_start_update', 'semantic_lr', 'acoustic_lr',
                'semantic_warmup', 'acoustic_warmup', 'min_lr_ratio')
        if any(old['optim'].get(key, 0) != cfg['optim'][key] for key in keys):
            raise ValueError('Same-stage resume must preserve learning-rate schedule semantics')
        if old['data']['degradation'] != cfg['data']['degradation']:
            raise ValueError('Same-stage resume must preserve degradation policy')
    for key in ('config', 'loader', 'sample_rate', 'min_original_sample_rate'):
        if old['data'].get(key) != cfg['data'][key]:
            raise ValueError(f'Curriculum resume changed data.{key}')
    for key in ('batching', 'duration_index', 'sort_window_batches', 'spectral_device'):
        if old['data'].get(key, DEFAULTS['data'][key]) != cfg['data'][key]:
            raise ValueError(f'Curriculum resume changed data.{key}')
    if cfg['data']['batching'] == 'dynamic_frames':
        if old.get('batch') != cfg['batch'] or old['seed'] != cfg['seed']:
            raise ValueError('Curriculum resume changed frame sampling or microbatch settings')


def qwen_spec(path):
    from .layers import QwenSpec
    content = json.loads((Path(path) / 'config.json').read_text())
    return QwenSpec(**{key: content[key] for key in QwenSpec.__dataclass_fields__ if key in content})


def dream_spec(path):
    """Read Dream's native decoder dimensions without importing transformers.

    Dream-v0 stores ``head_dim`` implicitly as hidden_size / num_attention_heads;
    deriving it here also keeps config validation usable on the host shell where
    the Ascend image (and transformers) is not installed.
    """
    from .layers import QwenSpec
    config_file = Path(path) / 'config.json'
    if config_file.is_file():
        content = json.loads(config_file.read_text())
    else:
        try:
            from transformers import AutoConfig
            remote = AutoConfig.from_pretrained(str(path), trust_remote_code=True)
        except Exception as exc:
            raise FileNotFoundError(
                f'Dream config not found at {config_file}; provide a local Dream checkpoint '
                'or a resolvable HuggingFace model id'
            ) from exc
        content = remote.to_dict()
    hidden = int(content['hidden_size'])
    heads = int(content['num_attention_heads'])
    head_dim = int(content.get('head_dim') or (hidden // heads))
    if hidden != heads * head_dim:
        raise ValueError('Dream config hidden_size is not divisible by num_attention_heads')
    return QwenSpec(
        hidden_size=hidden,
        intermediate_size=int(content['intermediate_size']),
        num_hidden_layers=int(content['num_hidden_layers']),
        num_attention_heads=heads,
        num_key_value_heads=int(content.get('num_key_value_heads') or heads),
        head_dim=head_dim,
        rms_norm_eps=float(content.get('rms_norm_eps', 1e-6)),
        rope_theta=float(content.get('rope_theta', 1000000.0)),
        max_position_embeddings=int(content.get('max_position_embeddings', 131072)),
    )
