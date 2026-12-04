from __future__ import annotations

import json
import math
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import torch


def setup_runtime(threads):
    from enhance_dream.device import ensure_npu_imported
    ensure_npu_imported()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(threads)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def sync(device):
    if device.type == 'npu':
        torch.npu.synchronize(device)
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


def seed_all(seed):
    from enhance_dream.device import manual_seed_all
    manual_seed_all(seed)


def make_optimizer(model, cfg):
    params = model.named_branch_parameters()
    groups = [{'params': [value for _, value in params[name]], 'name': name,
               'lr': cfg[name + '_lr'], 'initial_lr': cfg[name + '_lr']}
              for name in ('semantic', 'acoustic')]
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=cfg['weight_decay'], foreach=False)


def set_learning_rates(optimizer, cfg, step):
    offset = cfg.get('schedule_start_update', 0)
    step = max(0, step - offset)
    total = cfg['max_updates'] - offset
    for group in optimizer.param_groups:
        warmup = cfg[group['name'] + '_warmup']
        if warmup and step < warmup:
            scale = (step + 1) / warmup
        else:
            progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
            scale = cfg['min_lr_ratio'] + (1 - cfg['min_lr_ratio']) * (1 + math.cos(math.pi * progress)) / 2
        group['lr'] = cfg[group['name'] + '_lr'] * scale
        group['initial_lr'] = cfg[group['name'] + '_lr']


def atomic_save(payload, destination):
    destination = Path(destination)
    tmp = destination.with_name(destination.name + f'.tmp-{os.getpid()}')
    torch.save(payload, tmp)
    os.replace(tmp, destination)


def training_state(model):
    return {name: value.detach().cpu() for name, value in model.named_parameters() if value.requires_grad}


def restore_model(model, state):
    expected = {name for name, value in model.named_parameters() if value.requires_grad}
    if set(state) != expected:
        raise ValueError(f'Checkpoint trainable parameter mismatch: missing={expected-set(state)}, extra={set(state)-expected}')
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise ValueError(result.unexpected_keys)


def build_joint_warmstart(path, cfg, device, *, builder=None, source_path=None):
    """Reconstruct a frozen-semantic checkpoint, then enable joint training.

    Historical checkpoints omit frozen tensors. Rebuilding with THEIR seed,
    config and dtype before unfreezing preserves even the original random
    S3/Whisper heads and BF16-rounded frozen adapters. Optimizer/RNG/cursors
    from the old 90k run are deliberately not restored.
    """
    if builder is None:
        from .model import build_model
        builder = build_model
    payload = torch.load(resolve_checkpoint(path), map_location='cpu', weights_only=False)
    if payload.get('format') not in ('qwen3_transfusion_v1', 'qwen3_transfusion_inference_v1'):
        raise ValueError('Not a Transfusion checkpoint')
    saved, update, state = payload['config'], payload['update'], payload['model']
    del payload  # Drop the old Adam state before allocating the model.
    old, new = saved['model'], cfg['model']
    if (old.get('semantic_architecture') != 'dream7b' or old['semantic_mode'] != 'frozen'
            or old.get('semantic_fm_grad', False) or new['semantic_mode'] != 'lora'
            or not new['semantic_fm_grad']):
        raise ValueError('Expected explicit frozen Dream -> joint LoRA warmstart')
    allowed = {'semantic_mode', 'semantic_fm_grad'}
    if {k: v for k, v in old.items() if k not in allowed} != {k: v for k, v in new.items() if k not in allowed}:
        raise ValueError('Warmstart must preserve the entire source model architecture')
    for key in ('seed', 'dream_path', 'whisper_path', 's3_path'):
        if saved[key] != cfg[key]:
            raise ValueError(f'Warmstart must preserve frozen initialization: {key}')
    if saved['optim']['mixed_precision'] != cfg['optim']['mixed_precision']:
        raise ValueError('Warmstart must preserve source initialization dtype')
    seed_all(saved['seed'])
    model = builder(saved, device, merge_frozen_lora=False)
    # Strict against the SOURCE trainable set, before enabling new parameters.
    restore_model(model, state)
    tensors, parameters = len(state), sum(v.numel() for v in state.values())
    del state
    model.enable_joint_from_frozen()
    model.initialization['joint_warmstart'] = dict(
        checkpoint=str(source_path or path), source_update=update,
        restored_tensors=tensors, restored_parameters=parameters,
        frozen_state='reconstructed from source config, seed and original base/TIMUSE weights',
        optimizer_restored=False, rng_restored=False, data_cursor_restored=False, start_update=0)
    return model


def save_checkpoint(model, optimizer, cfg, update, accelerator, output_dir, data_state=None):
    from enhance_dream.device import get_rng_state
    rng = {'python': random.getstate(), **get_rng_state()}
    rngs = [None] * accelerator.num_processes
    if accelerator.num_processes > 1:
        torch.distributed.all_gather_object(rngs, rng)
    else:
        rngs[0] = rng
    path = Path(output_dir) / f'model_{update}.pt'
    if accelerator.is_main_process:
        bare = accelerator.unwrap_model(model)
        payload = {'format': 'qwen3_transfusion_v1', 'config': cfg, 'update': update,
                   'model': training_state(bare), 'optimizer': optimizer.state_dict(), 'rng': rngs,
                   'scheduler': {'step': update, 'optim': cfg['optim']}, 'data_state': data_state,
                   'initialization': bare.initialization}
        atomic_save(payload, path)
        # A small, atomic pointer avoids copying another multi-GB checkpoint.
        pointer = Path(output_dir) / 'latest.json'
        temp = pointer.with_suffix('.json.tmp')
        temp.write_text(json.dumps({'checkpoint': path.name, 'update': update}) + '\n')
        os.replace(temp, pointer)
    accelerator.wait_for_everyone()
    return path


def resolve_checkpoint(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'latest.json'
    if path.suffix == '.json':
        path = path.parent / json.loads(path.read_text())['checkpoint']
    return path


def load_checkpoint(path, model, optimizer=None, rank=0, *, expected_config=None, world_size=None):
    from enhance_dream.device import set_rng_state
    payload = torch.load(resolve_checkpoint(path), map_location='cpu', weights_only=False)
    if payload.get('format') not in ('qwen3_transfusion_v1', 'qwen3_transfusion_inference_v1'):
        raise ValueError('Not a Transfusion checkpoint')
    if expected_config is not None:
        from .config import validate_training_resume
        validate_training_resume(expected_config, payload['config'], payload['update'])
        if optimizer is not None and expected_config['data']['batching'] == 'dynamic_frames':
            if not payload.get('data_state'):
                raise ValueError('Dynamic-frame resume requires a consumed data cursor')
    if optimizer is not None and world_size is not None and len(payload.get('rng', [])) != world_size:
        raise ValueError('Exact RNG resume requires the original world size')
    saved_model = payload['config']['model']
    if (saved_model.get('semantic_architecture') == 'ctc_latent_cfm'
            and saved_model.get('ctc_condition_source', 'noisy') != model.ctc_condition_source):
        raise ValueError('Checkpoint CTC clean/noisy condition source mismatch')
    if saved_model.get('semantic_architecture', 'qwen') != getattr(model, 'semantic_architecture', 'qwen'):
        raise ValueError('Checkpoint semantic architecture mismatch; use the matching Dream/Qwen config')
    # Continuous/frozen semantic encoders (for example OmniASR CTC) do not
    # need to expose the legacy flag as an instance attribute.  Treat a
    # missing attribute as the historical default ``False`` while retaining
    # the strict mismatch check for models that do expose it.
    model_semantic_fm_grad = getattr(model, 'semantic_fm_grad', False)
    if saved_model.get('semantic_fm_grad', False) != model_semantic_fm_grad:
        raise ValueError('Checkpoint semantic_fm_grad mismatch; joint FM training '
                         'must be an explicit new experiment, not a silent resume change')
    saved_conditioning = saved_model.get('semantic_fm_conditioning', 'gt_clean')
    saved_layout = saved_model.get('noisy_mel_layout', 'concat')
    # The original Native-latent configs inherited these Qwen defaults, but
    # NativeLatentCFM has always used continuous latents and SenSE concat.
    # Normalize only that historical pair; config-to-config validation above
    # still rejects changes to the experiment, and parameter loading is strict.
    if (saved_model.get('semantic_architecture') == 'native_latent_cfm'
            and (saved_conditioning, saved_layout) == ('gt_clean', 'prefix')):
        saved_conditioning, saved_layout = 'continuous_latent', 'concat'
    if saved_conditioning != getattr(model, 'semantic_fm_conditioning', 'gt_clean'):
        raise ValueError('Checkpoint semantic_fm_conditioning mismatch; use the matching '
                         'DLM latent/predicted-token experiment')
    if (saved_layout != model.noisy_mel_layout or
            saved_model['use_noisy_mel'] != model.use_noisy_mel):
        raise ValueError('Checkpoint noisy Mel layout/use_noisy_mel mismatch; '
                         'use its saved architecture or start a new experiment')
    restore_model(model, payload['model'])
    if 'initialization' in payload:
        model.initialization = payload['initialization']
    if optimizer is not None:
        if 'optimizer' not in payload:
            raise ValueError('Inference export cannot resume optimizer state')
        optimizer.load_state_dict(payload['optimizer'])
        if rank >= len(payload['rng']):
            raise ValueError('Exact RNG resume requires the original world size')
        state = payload['rng'][rank]
        random.setstate(state['python'])
        set_rng_state(state)
    return payload


def export_checkpoint(path, destination):
    payload = torch.load(resolve_checkpoint(path), map_location='cpu', weights_only=False)
    atomic_save({key: payload[key] for key in ('config', 'update', 'model', 'initialization') if key in payload} |
                {'format': 'qwen3_transfusion_inference_v1'}, destination)


def device_audit(model, frontend, device, require_grad=False):
    """Fail on misplaced parameters/buffers; hook real encoder inputs separately."""
    device = canonical_device(device)
    report = {}
    for name, module in model.named_children():
        params = list(module.parameters())
        bad = [str(p.device) for p in params if p.device != device]
        buffers = [str(b.device) for b in module.buffers() if b.device != device]
        if bad or buffers:
            raise RuntimeError(f'{name} has misplaced parameters/buffers: {bad + buffers}')
        report[name] = {'device': str(device), 'dtypes': sorted({str(p.dtype) for p in params}),
                        'trainable': sum(p.numel() for p in params if p.requires_grad)}
    if frontend.s3 is not None:
        if any(p.device != device for p in frontend.s3.parameters()):
            raise RuntimeError('S3 encoder is not on the training accelerator')
    if require_grad:
        for branch, entries in model.named_branch_parameters().items():
            # An acoustic-only ablation intentionally has no trainable
            # semantic parameters.  Empty groups are valid and must not make
            # the device/gradient audit fail before the acoustic update.
            if not entries:
                continue
            if not any(p.grad is not None for _, p in entries):
                raise RuntimeError(f'{branch} has no gradients')
            for name, p in entries:
                if p.grad is None:
                    raise RuntimeError(f'Trainable parameter has no gradient: {name}')
                if p.grad.device != device or not bool(p.grad.isfinite().all()):
                    raise RuntimeError(f'Invalid gradient: {name}')
    report['frontend'] = frontend.last_devices
    return report


def canonical_device(device):
    device = torch.device(device)
    if device.index is None and device.type in ('npu', 'cuda'):
        device = torch.device(device.type, getattr(torch, device.type).current_device())
    return device


class Timer:
    def __init__(self, device):
        self.device, self.values = device, {}

    @contextmanager
    def measure(self, name):
        sync(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            sync(self.device)
            self.values[name] = self.values.get(name, 0.0) + time.perf_counter() - start

    def wrap(self, obj, name, label):
        original = getattr(obj, name)
        def wrapped(*args, **kwargs):
            with self.measure(label):
                return original(*args, **kwargs)
        setattr(obj, name, wrapped)


def metric_record(metrics):
    semantic = metrics.get('semantic_loss', metrics['ntp_loss'])
    result = {key: float(metrics[key]) for key in ('fm_loss', 'token_accuracy')}
    result.update(ntp_loss=float(semantic), semantic_loss=float(semantic), dlm_loss=float(semantic))
    modes = metrics['modes']
    for value, label in enumerate(('gt', 'predicted', 'drop')):
        selected = modes == value
        result['fraction_' + label] = float(selected.float().mean())
        if bool(selected.any()):
            result['fm_' + label] = float(metrics['fm_per_sample'][selected].mean())
    result['generated_tokens'] = int(metrics['generated_lengths'].sum())
    result['generation_capped'] = int(metrics['generation_capped'].sum())
    return result
