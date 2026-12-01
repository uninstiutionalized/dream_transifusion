"""Integrity and checkpoint scheduling tests without model/accelerator dependencies."""
import copy
import json
from pathlib import Path

import pytest

from urgent_validation.dataset import choose, materialize
from urgent_validation.infer import decoder_config, semantic_run_config
from urgent_validation.queue import atomic_json, due, enqueue
from urgent_validation.worker import metric_rows


@pytest.fixture
def validation_setup(tmp_path):
    from urgent_validation.queue import settings
    cfg = copy.deepcopy(settings())
    manifest = tmp_path/'manifest.json'
    atomic_json(manifest, {'rows': [{'id': f'fileid_{i}'} for i in range(200)]})
    cfg.update(dataset=str(manifest), queue_dir=str(tmp_path/'queue'))
    path = tmp_path/'policy.json'
    atomic_json(path, cfg)
    checkpoint = tmp_path/'model_10000.pt'
    checkpoint.write_bytes(b'checkpoint')
    return path, checkpoint


def test_checkpoint_milestones_and_duplicate_final_save(validation_setup):
    config, checkpoint = validation_setup
    assert not due(0, config_path=config)
    assert not due(9999, config_path=config)
    assert due(10000, config_path=config) and due(60000, config_path=config)
    assert not due(10000, diagnostic=True, config_path=config)
    first = enqueue(checkpoint, 10000, 'cfm', {}, config_path=config)
    second = enqueue(checkpoint, 10000, 'cfm', {}, config_path=config)
    assert first == second
    assert len(list(first.parent.glob('*.json'))) == 1
    saved = json.loads(first.read_text())
    assert saved['update'] == 10000
    assert saved['policy']['cfg_strength'] == .5


def test_mutable_checkpoints_rejected(validation_setup):
    config, checkpoint = validation_setup
    last = checkpoint.parent/'model_last.pt'
    last.symlink_to(checkpoint)
    with pytest.raises(ValueError, match='immutable'):
        enqueue(last, 10000, 'continuous', {}, config_path=config)


def test_subset_requires_unique_200(validation_setup):
    config, checkpoint = validation_setup
    cfg = json.loads(config.read_text())
    atomic_json(cfg['dataset'], {'rows': [{'id': 'same'}]*200})
    with pytest.raises(ValueError, match='200 unique'):
        enqueue(checkpoint, 10000, 'cfm', {}, config_path=config)


def test_sampling_is_fixed_and_preserves_small_strata():
    rows = [{'id': str(i), 'language': 'en' if i < 800 else 'zh',
             'duration': 5 if i % 2 else 12} for i in range(1000)]
    selected = choose(rows)
    assert choose(list(reversed(rows))) == selected
    assert len({r['id'] for r in selected}) == 200
    assert sum(r['language'] == 'zh' for r in selected) == 40
    assert sum(r['duration'] > 10 for r in selected) == 100


def test_materialized_asr_references_are_subset_only(tmp_path):
    noisy, clean = tmp_path/'n.flac', tmp_path/'c.flac'
    noisy.touch(); clean.touch()
    data = {'rows': [dict(id='fileid_123', noisy=str(noisy), clean=str(clean),
                         text='hello world', language='eng')]}
    out = materialize(data, tmp_path/'view')
    assert (out/'noisy/fileid_123.flac').resolve() == noisy
    assert (out/'asr/text').read_text() == 'fileid_123 hello world\n'
    materialize(data, out)


def test_decoder_architecture_and_bridge_are_preserved():
    cfg = {'model': dict(dim=1024, depth=22, text_num_embeds=8192,
                        text_alignment='rate_matched', text_token_rate=16.67, mel_frame_rate=93.75)}
    result, variant = decoder_config(cfg)
    assert result['model']['arch']['text_alignment'] == 'rate_matched'
    assert result['model']['text_num_embeds'] == 8192 and variant == 'standard'
    assert cfg['model']['text_num_embeds'] == 8192
    for flag, expected in [('hotstart','hotstart'), ('legacy_input_hotstart','legacy_hotstart')]:
        legacy = {'model': {'arch': {'dim':1024}, 'mel_spec': {'n_mel_channels':100}, flag: True}}
        assert decoder_config(legacy, 'legacy_cfm')[1] == expected


def test_metric_integrity_rejects_duplicate_rows(tmp_path):
    path = tmp_path/'quality.csv'
    path.write_text('filename,SIG\n/a/fileid_1.wav,3\n/a/fileid_1.wav,3\n')
    with pytest.raises(ValueError, match='metric IDs'):
        metric_rows(path, ['fileid_1', 'fileid_2'])
    path.write_text('filename,SIG\n/a/fileid_1.wav,3\nAverage,3\n')
    assert len(metric_rows(path, ['fileid_1'])) == 1


def test_container_wrapper_zero_exit_is_not_success(tmp_path, monkeypatch):
    from urgent_validation.worker import docker
    # The HPC wrapper has returned 0 for a failing container; require its
    # in-container completion marker rather than accepting the wrapper status.
    monkeypatch.setattr('urgent_validation.worker.subprocess.run', lambda *a, **kw: None)
    spec = dict(output=str(tmp_path), id='test', parent_job=None,
                training_dir=str(tmp_path/'run/stage1'), update=10000)
    with pytest.raises(RuntimeError, match='did not succeed'):
        docker(spec, 4, 'publish', 'image', ['false'])


def test_semantic_decoder_does_not_reuse_stale_training_architecture(tmp_path):
    import yaml
    companion = tmp_path/'cfm'
    companion.mkdir()
    (companion/'resolved_config.yaml').write_text(yaml.safe_dump(
        {'model': dict(dim=1024, depth=22, text_num_embeds=4096)}))
    spec = dict(output=str(tmp_path), training_config=dict(audio_backend='s3_sense',
        sense_fm_config='old28.yaml', sense_vocoder_path='missing'),
        policy=dict(s3_decoder=str(companion/'model_60000.pt'), vocoder='/correct/vocoder'))
    directory = semantic_run_config(spec)
    config = json.loads((directory/'config.json').read_text())
    assert yaml.safe_load(Path(config['sense_fm_config']).read_text())['model']['arch']['depth'] == 22
    assert config['sense_vocoder_path'] == '/correct/vocoder'
    assert spec['training_config']['sense_fm_config'] == 'old28.yaml'


def test_cancelled_request_never_recreates_deleted_experiment(tmp_path):
    from urgent_validation.worker import run
    output = tmp_path/'deleted_experiment'
    request = tmp_path/'request.json'
    atomic_json(request, dict(cancelled=True, output=str(output)))
    run(request, 6, retry_failed=True)
    assert not output.exists()
