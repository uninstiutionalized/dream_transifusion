"""Real manifests and audio: filtering, mmap workers, crop/degradation replay."""
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from scripts.prepare_transfusion_data import prepare
from enhance_transfusion.batching import load_duration_tables
from enhance_transfusion.pairs import Pairs, collate_pairs, worker_init
from online_degrade_pairs.filelist_manifest import load_filelist_manifest


def inventory(root):
    durations = root / 'durations'
    durations.mkdir()
    audio = root / 'audio'
    audio.mkdir()
    sf.write(audio / 'speech.wav', np.sin(np.arange(16000) * .1).astype('float32'), 16000)
    sources = []
    for name, language in [('emilia_en', 'en'), ('emilia_zh', 'zh'), ('mls_german', 'de')]:
        manifest = root / (name + '.json')
        # Same actual recording via different relative names is fine for this
        # metadata fixture; the sampler replay test below uses only speech.wav.
        entries = {'too_short.wav': .49, 'speech.wav': .5, 'last.wav': 30., 'too_long.wav': 30.01}
        manifest.write_text(json.dumps(dict(root=str(audio), files=list(entries), num_files=4,
            filter=dict(operator='>', threshold=3.4))))
        (durations / (name + '.durations.json')).write_text(json.dumps(dict(durations=entries)))
        sources.append(dict(name=name, language=language, type='filelist', filelist=str(manifest), weight=1))
    config = root / 'recipe.yaml'
    config.write_text(yaml.safe_dump(dict(duration_index_dir=str(durations), clean_sources=sources,
                                         noise_sources=[], rir_sources=[])))
    return config


def test_quality_duration_language_mix_and_spawn_safe_paths(tmp_path):
    config = inventory(tmp_path)
    output, index, recipe = tmp_path / 'packed', tmp_path / 'index.json', tmp_path / 'new.yaml'
    report = prepare(config, output, index, recipe)
    assert report['num_files'] == 6
    specs = yaml.safe_load(recipe.read_text())['clean_sources']
    assert [s['weight'] for s in specs] == [.7, .2, .1]
    tables = load_duration_tables(index, specs)
    for spec, durations in zip(specs, tables):
        manifest = load_filelist_manifest(spec['filelist'])
        assert list(manifest.files) == ['speech.wav', 'last.wav']
        assert [durations[i] for i in range(2)] == [.5, 30.]
        serialized = pickle.dumps(manifest)
        assert len(serialized) < 4096
        assert pickle.loads(serialized).resolve(0) == tmp_path / 'audio/speech.wav'
        assert manifest.to_dict()['format'] == 'packed_paths_v1'
    assert prepare(config, output, index, recipe) == report
    parent = tmp_path / 'emilia_en.json'
    parent.write_text(parent.read_text() + ' ')
    with pytest.raises(ValueError, match='Input changed'):
        prepare(config, output, index, recipe)


def test_seeded_audio_pairs_match_spawn_worker_and_fail_on_missing_audio(tmp_path):
    inventory(tmp_path)
    # Exercise actual 16 -> 24 kHz decoding, random crop and random clipping.
    manifest = tmp_path / 'single.json'
    manifest.write_text(json.dumps(dict(root=str(tmp_path / 'audio'), files=['speech.wav'])))
    recipe = tmp_path / 'pairs.yaml'
    recipe.write_text(yaml.safe_dump(dict(clean_sources=[dict(name='emilia_en', type='filelist',
        filelist=str(manifest), weight=1, language='en')], noise_sources=[], rir_sources=[])))
    policy = tmp_path / 'degradation.yaml'
    policy.write_text(yaml.safe_dump(dict(version=2, name='test', scenarios=dict(device=dict(
        probability=1., difficulty_weights=dict(mild=1.), variants=[dict(weight=1., effects=['clip'])])),
        effect_parameters=dict(clip_bound=dict(mild=[.1, .7])))))
    cfg = dict(seed=123, data=dict(recipe=str(recipe)), batch=dict(max_seconds=.5),
               stages=[dict(degradation=str(policy))] * 2)
    dataset = Pairs(cfg, 1)
    ticket = (0, 0, 123456, (0, 1))
    expected = dataset[ticket]
    dataset[(0, 0, 876, (0, 2))]  # Simulate prefetched/unconsumed work.
    repeated = dataset[ticket]
    assert expected['metadata']['draw_seed'] == repeated['metadata']['draw_seed'] == ticket[2]
    assert expected['clean'].numel() == 12000
    assert not torch.equal(expected['clean'], expected['degraded'])
    for key in ('clean', 'degraded'):
        torch.testing.assert_close(expected[key], repeated[key], rtol=0, atol=0)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=[[ticket]], collate_fn=collate_pairs,
        num_workers=1, multiprocessing_context='spawn', worker_init_fn=worker_init)
    actual = next(iter(loader))[0]
    for key in ('clean', 'degraded'):
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
    (tmp_path / 'audio/speech.wav').unlink()
    with pytest.raises(Exception):
        dataset[ticket]  # Never silently redraw a different file.
