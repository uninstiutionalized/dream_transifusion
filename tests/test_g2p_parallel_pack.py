"""Parallel packing preserves corpus order/indices and global validation."""
import json
from pathlib import Path
import sqlite3

import pytest
import yaml

from enhance_cfm.g2p_corpus import G2PRecords, load_g2p_duration_tables, validate_training_record
from enhance_cfm.melo_phonemes import load_vocabulary
from scripts.pack_g2p_training_cache import PackingPathResolver, pack


@pytest.fixture
def data(tmp_path):
    audio = tmp_path/'audio'
    audio.mkdir()
    vocab = load_vocabulary()
    caches = []
    for shard in range(3):
        cache = tmp_path/f'cache_{shard}'
        cache.mkdir()
        rows = []
        for i in range(4):
            name = f'sample_{shard}_{i}'
            path = audio/(name+'.wav')
            path.touch()
            rows.append(dict(id=name, audio_path=str(path), text='hello', normalized_text='hello',
                language='en' if i%2 == 0 else 'de', melo_language='EN',
                frontend=vocab['version'], upstream_revision=vocab['upstream_revision'],
                source_sha256='test_resources', vocabulary_sha256=vocab['sha256'],
                phone_ids=[0,19,20,0], tone_ids=[7]*4, language_ids=[2]*4, phoneme_length=4,
                status='ok', complete_utterance=True, decoded_duration_verified=True,
                decoded_duration=.5+i*.25))
        (cache/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (cache/'summary.json').write_text(json.dumps(dict(partial=False, counts=dict(accepted=4),
            num_shards=3, shard_index=shard, input_sources=[dict(path='metadata.jsonl',
                source_size=90, source_mtime_ns=123, range_start=shard*30, range_end=(shard+1)*30)])))
        caches.append(cache)
    parent = tmp_path/'parent.yaml'
    parent.write_text(yaml.safe_dump(dict(noise_sources=[], rir_sources=[])))
    return caches, dict(parent_recipe=parent, audio_root=audio), vocab


def test_parallel_preserves_serial_bytes_and_indices(data, tmp_path):
    caches, opts, _ = data
    serial = pack(caches, tmp_path/'serial', **opts)
    parallel = pack(caches, tmp_path/'parallel', workers=3, **opts)
    for key in ('records', 'languages', 'diagnostic'):
        assert parallel[key] == serial[key]
    assert parallel['hours'] == pytest.approx(serial['hours'], rel=1e-14)
    for language in ('en','de'):
        for suffix in ('jsonl','u64','f32'):
            assert (tmp_path/'serial'/f'{language}.{suffix}').read_bytes() == (tmp_path/'parallel'/f'{language}.{suffix}').read_bytes()
        cache = G2PRecords(tmp_path/'parallel'/f'{language}.index.json')
        assert len(cache) == 6
        assert cache[0]['id'].startswith('sample_0')
        assert cache[5]['id'].startswith('sample_2')
    specs = yaml.safe_load((tmp_path/'parallel/recipe.yaml').read_text())['clean_sources']
    tables = load_g2p_duration_tables(tmp_path/'parallel/duration_index.json', specs,
        audio_root=opts['audio_root'], source_sha256='test_resources')
    assert sum(map(len,tables)) == 12


@pytest.mark.parametrize('duplicate', ['id','audio_path','symlink'])
def test_global_duplicate_detection_across_workers(data, tmp_path, duplicate):
    caches, opts, _ = data
    first = json.loads((caches[0]/'records.jsonl').read_text().splitlines()[0])
    path = caches[2]/'records.jsonl'
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    if duplicate == 'symlink':
        alias = opts['audio_root']/'alias.wav'
        alias.symlink_to(first['audio_path'])
        rows[0]['audio_path'] = str(alias)
    else:
        rows[0][duplicate] = first[duplicate]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(sqlite3.IntegrityError):
        pack(caches, tmp_path/'parallel', workers=2, **opts)
    assert not (tmp_path/'parallel/summary.json').exists()


def test_cached_resolver_rejects_symlink_escape(data, tmp_path):
    caches, opts, vocab = data
    r = json.loads((caches[0]/'records.jsonl').read_text().splitlines()[0])
    outside = tmp_path/'outside.wav'
    outside.touch()
    link = opts['audio_root']/'escape.wav'
    link.symlink_to(outside)
    resolver = PackingPathResolver(opts['audio_root'])
    assert resolver(r['audio_path']) == Path(r['audio_path']).resolve()
    with pytest.raises(ValueError, match='outside'):
        validate_training_record(dict(r,audio_path=str(link)), audio_root=opts['audio_root'],
                                 vocabulary=vocab, path_resolver=resolver)


def test_parallel_rejects_mixed_frontend_versions(data, tmp_path):
    caches, opts, _ = data
    path = caches[2]/'records.jsonl'
    rows = [dict(json.loads(l),source_sha256='other_version') for l in path.read_text().splitlines()]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError, match='Mixed frontend'):
        pack(caches, tmp_path/'parallel', workers=2, **opts)
