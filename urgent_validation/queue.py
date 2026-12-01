"""Small atomic requests published only after an immutable checkpoint is saved."""
from __future__ import annotations

import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/evaluation/urgent200.json'


def absolute(path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False, default=str)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@lru_cache(maxsize=8)
def settings(config_path=None):
    cfg = read(config_path or os.environ.get('URGENT_VALIDATION_CONFIG', DEFAULT_CONFIG))
    if int(cfg['every_updates']) <= 0:
        raise ValueError('every_updates must be positive')
    return cfg


def due(update, *, diagnostic=False, config_path=None):
    cfg = settings(config_path)
    return bool(cfg['enabled'] and not diagnostic and update > 0
                and update % int(cfg['every_updates']) == 0)


def enqueue(checkpoint, update, family, training_config, *, diagnostic=False, config_path=None):
    """Called by rank zero AFTER save. Repeated final saves don't duplicate requests."""
    if not due(update, diagnostic=diagnostic, config_path=config_path):
        return None
    if family not in {'cfm', 'continuous', 'semantic', 'ar', 'legacy_cfm'}:
        raise ValueError(f'Unknown training family: {family}')
    checkpoint = Path(checkpoint).absolute()
    if checkpoint.is_symlink() or checkpoint.name in {'model_last.pt', 'latest.pt'}:
        raise ValueError('Validation requires a numbered, immutable checkpoint')
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError(checkpoint)
    cfg = settings(config_path)
    dataset_path = absolute(cfg['dataset'])
    dataset = read(dataset_path)
    ids = [r['id'] for r in dataset['rows']]
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError('Production validation requires exactly 200 unique IDs')
    fingerprint = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    identity = hashlib.sha256(f'{checkpoint}:{update}:{fingerprint}'.encode()).hexdigest()[:16]
    output = checkpoint.parent / 'validation_urgent200' / f'update_{update:08d}'
    policy = dict(cfg)
    for key in ('dataset', 's3_decoder', 'longcat_decoder', 'vocoder'):
        policy[key] = str(absolute(policy[key]))
    spec = dict(version=1, id=identity, family=family, checkpoint=str(checkpoint),
                update=int(update), training_dir=str(checkpoint.parent), output=str(output),
                dataset_sha256=fingerprint, policy=policy, training_config=training_config,
                parent_job=os.environ.get('VC_JOB_ID', os.environ.get('JOB_ID')),
                created_at=time.time())
    # One producer (rank zero) per run. Exclusive create protects reruns as well.
    request = absolute(cfg['queue_dir']) / f'{identity}.json'
    request.parent.mkdir(parents=True, exist_ok=True)
    if request.exists():
        old = read(request)
        if any(old[k] != spec[k] for k in ('checkpoint', 'update', 'dataset_sha256', 'family')):
            raise ValueError(f'Validation request conflict: {request}')
        return request
    atomic_json(output / 'request.json', spec)
    temporary = request.with_suffix(f'.{os.getpid()}.tmp')
    atomic_json(temporary, spec)
    try:
        os.link(temporary, request)
    except FileExistsError:
        pass
    finally:
        temporary.unlink()
    print(f'URGENT200_QUEUED update={update} checkpoint={checkpoint} request={request}', flush=True)
    return request
