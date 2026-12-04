#!/usr/bin/env python3
"""Pack verified Emilia G2P JSONL caches into a frame-sampled training recipe."""
import argparse
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import sqlite3
import struct
import sys
import tempfile
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enhance_cfm.g2p_corpus import sha256_file, validate_training_record
from enhance_cfm.melo_phonemes import DEFAULT_VOCAB, load_vocabulary

DEFAULT_AUDIO = '/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005/audio'


def validate_shard_coverage(summaries):
    """A formal recipe must contain every source byte range exactly once."""
    groups = {}
    for summary in summaries:
        for source in summary.get('input_sources', []):
            groups.setdefault(source['path'], []).append((summary, source))
    for name, pairs in groups.items():
        shard_counts = {summary.get('num_shards', 1) for summary, _ in pairs}
        if len(shard_counts) != 1:
            raise ValueError(f'Mixed shard partitions: {name}')
        count = shard_counts.pop()
        if len(pairs) != count or {s.get('shard_index', 0) for s, _ in pairs} != set(range(count)):
            raise ValueError(f'Incomplete or duplicate shards: {name}')
        if count > 1:
            identities = {(r['source_size'], r['source_mtime_ns']) for _, r in pairs}
            if len(identities) != 1:
                raise ValueError(f'Metadata changed across shards: {name}')
            size, _ = identities.pop()
            for summary, source in pairs:
                i = summary['shard_index']
                if (source['range_start'], source['range_end']) != (size*i//count, size*(i+1)//count):
                    raise ValueError(f'Invalid shard byte range: {name}')


class PackingPathResolver:
    """Cache immutable source directories while still resolving symlink files."""
    def __init__(self, audio_root):
        self.root = Path(audio_root)
        self.resolved_root = self.root.resolve()

    @staticmethod
    @lru_cache(maxsize=16384)
    def directory(path):
        return path.resolve()

    def __call__(self, path):
        path = Path(path)
        if path == self.root:
            return self.resolved_root
        if path.is_symlink() or path.name in ('', '.', '..'):
            return path.resolve()
        return self.directory(path.parent)/path.name


def _pack_serial(caches, output, *, parent_recipe, audio_root, vocab_path=DEFAULT_VOCAB,
                 diagnostic=False, fast_paths=False):
    summaries = [json.loads((Path(cache)/'summary.json').read_text()) for cache in caches]
    if not diagnostic:
        if any(s.get('partial') for s in summaries):
            raise ValueError('Partial G2P cache requires --diagnostic and cannot train formally')
        validate_shard_coverage(summaries)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    vocab = load_vocabulary(vocab_path)
    parent = yaml.safe_load(Path(parent_recipe).read_text())
    resolver = PackingPathResolver(audio_root) if fast_paths else None
    sources, fingerprints, inputs = {}, set(), []
    with ExitStack() as stack:
        db = sqlite3.connect(output/'membership.sqlite')
        stack.callback(db.close)
        stack.enter_context(db)
        db.execute('CREATE TABLE samples (id TEXT PRIMARY KEY, audio_path TEXT UNIQUE)')
        for cache in caches:
            cache = Path(cache).resolve()
            summary = json.loads((cache/'summary.json').read_text())
            if summary.get('partial') and not diagnostic:
                raise ValueError('Partial G2P cache requires --diagnostic and cannot train formally')
            inputs.append(dict(cache=str(cache), summary_sha256=sha256_file(cache/'summary.json')))
            accepted = 0
            with (cache/'records.jsonl').open() as handle:
                for line in handle:
                    row = json.loads(line)
                    resolved_audio = validate_training_record(row, audio_root=audio_root,
                        vocabulary=vocab, path_resolver=resolver)
                    language = row['language']
                    if language not in ('en', 'zh', 'de', 'fr', 'ja', 'ko'):
                        raise ValueError(f'Unexpected Emilia training language: {language}')
                    db.execute('INSERT INTO samples VALUES (?, ?)', (row['id'], str(resolved_audio)))
                    fingerprints.add(row['source_sha256'])
                    if len(fingerprints) != 1:
                        raise ValueError('Mixed frontend resource versions')
                    if language not in sources:
                        prefix = output/language
                        data = stack.enter_context(prefix.with_suffix('.jsonl').open('wb'))
                        offsets = stack.enter_context(prefix.with_suffix('.u64').open('wb'))
                        durations = stack.enter_context(prefix.with_suffix('.f32').open('wb'))
                        offsets.write(struct.pack('<Q', 0))
                        sources[language] = dict(count=0, seconds=0., data=data,
                                                 offsets=offsets, durations=durations)
                    item = sources[language]
                    # Compact model inputs; preserve text/audio identity and provenance.
                    keys = ('id', 'audio_path', 'text', 'normalized_text', 'language', 'melo_language',
                            'frontend', 'upstream_revision', 'source_sha256', 'vocabulary_sha256',
                            'phone_ids', 'tone_ids', 'language_ids', 'phoneme_length', 'status',
                            'complete_utterance', 'decoded_duration_verified', 'decoded_duration')
                    data = json.dumps({k:row[k] for k in keys}, ensure_ascii=False).encode()+b'\n'
                    item['data'].write(data)
                    item['offsets'].write(struct.pack('<Q', item['data'].tell()))
                    item['durations'].write(struct.pack('<f', row['decoded_duration']))
                    item['count'] += 1
                    item['seconds'] += row['decoded_duration']
                    accepted += 1
            if 'counts' in summary and accepted != summary['counts'].get('accepted', 0):
                raise ValueError(f'Incomplete cache records: {cache}')
        if not sources:
            raise ValueError('No training records')
    specs, duration_rows = [], []
    for language, item in sorted(sources.items()):
        prefix = output/language
        info = dict(format='g2p_records_v1', split='train', diagnostic=diagnostic,
                    num_files=item['count'], duration_hours=item['seconds']/3600,
                    audio_root=str(Path(audio_root).resolve()), vocabulary_sha256=vocab['sha256'],
                    source_sha256=next(iter(fingerprints)),
                    records=str(prefix.with_suffix('.jsonl')), offsets=str(prefix.with_suffix('.u64')),
                    durations=str(prefix.with_suffix('.f32')))
        info['record_bytes'] = Path(info['records']).stat().st_size
        for key in ('records', 'offsets', 'durations'):
            info[key+'_sha256'] = sha256_file(info[key])
        descriptor = prefix.with_suffix('.index.json')
        descriptor.write_text(json.dumps(info, indent=2)+'\n')
        name = 'g2p_emilia_'+language
        specs.append(dict(name=name, type='g2p_cache', filelist=str(descriptor),
                          language=language, weight=info['duration_hours']))
        duration_rows.append(dict(name=name, num_files=item['count'],
                                  descriptor_sha256=sha256_file(descriptor)))
    recipe = dict(clean_sources=specs, noise_sources=parent['noise_sources'], rir_sources=parent['rir_sources'],
                  g2p=dict(split='train', diagnostic=diagnostic, random_crop=False,
                           max_original_seconds=10., parent_recipe=str(Path(parent_recipe).resolve()),
                           parent_recipe_sha256=sha256_file(parent_recipe), input_caches=inputs))
    (output/'recipe.yaml').write_text(yaml.safe_dump(recipe, sort_keys=False))
    (output/'duration_index.json').write_text(json.dumps(dict(format='g2p_durations_v1', sources=duration_rows), indent=2)+'\n')
    summary = dict(records=sum(x['count'] for x in sources.values()),
                   hours=sum(x['seconds'] for x in sources.values())/3600,
                   languages={k:v['count'] for k,v in sources.items()}, diagnostic=diagnostic,
                   recipe=str(output/'recipe.yaml'), duration_index=str(output/'duration_index.json'))
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def _pack_worker(task):
    cache, output, parent_recipe, audio_root, vocab_path = task
    print('G2P_PACK_SHARD_START', str(cache), flush=True)
    result = _pack_serial([cache], output, parent_recipe=parent_recipe, audio_root=audio_root,
                          vocab_path=vocab_path, diagnostic=True, fast_paths=True)
    print('G2P_PACK_SHARD_DONE', str(cache), result['records'], flush=True)
    return result


def _parallel_pack(caches, output, *, parent_recipe, audio_root, vocab_path, diagnostic,
                   workers, scratch_root):
    summaries = [json.loads((Path(c)/'summary.json').read_text()) for c in caches]
    if not diagnostic:
        if any(s.get('partial') for s in summaries):
            raise ValueError('Partial G2P cache requires --diagnostic and cannot train formally')
        validate_shard_coverage(summaries)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    parent = yaml.safe_load(Path(parent_recipe).read_text())
    vocab = load_vocabulary(vocab_path)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='g2p-pack-', dir=scratch_root) as scratch:
        scratch = Path(scratch)
        tasks = [(Path(c).resolve(), scratch/f'shard_{i:02}', Path(parent_recipe).resolve(),
                  Path(audio_root).resolve(), Path(vocab_path).resolve()) for i,c in enumerate(caches)]
        counts = {}
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(_pack_worker, task): i for i,task in enumerate(tasks)}
            for future in as_completed(futures):
                counts[futures[future]] = future.result()
                progress = dict(stage='packing_shards', complete_shards=len(counts), total_shards=len(tasks),
                    records=sum(x['records'] for x in counts.values()), workers=workers,
                    elapsed_seconds=time.monotonic()-started)
                (output/'packing_progress.json').write_text(json.dumps(progress, indent=2)+'\n')
        # Global duplicate check runs on node-local disk. Source order is retained.
        db_path = scratch/'membership.sqlite'
        db = sqlite3.connect(db_path)
        db.execute('PRAGMA cache_size=-262144')
        db.execute('PRAGMA temp_store=MEMORY')
        db.execute('CREATE TABLE samples (id TEXT PRIMARY KEY, audio_path TEXT UNIQUE)')
        db.commit()
        sources, fingerprints = {}, set()
        with ExitStack() as stack:
            stack.callback(db.close)
            for i, task in enumerate(tasks):
                part = task[1]
                db.execute('ATTACH DATABASE ? AS shard', (str(part/'membership.sqlite'),))
                with db:
                    db.execute('INSERT INTO samples SELECT id, audio_path FROM shard.samples')
                db.execute('DETACH DATABASE shard')
                for descriptor in sorted(part.glob('*.index.json')):
                    info = json.loads(descriptor.read_text())
                    fingerprints.add(info['source_sha256'])
                    if len(fingerprints) != 1:
                        raise ValueError('Mixed frontend resource versions')
                    language = descriptor.name.split('.')[0]
                    if language not in sources:
                        prefix = output/language
                        data = stack.enter_context(prefix.with_suffix('.jsonl').open('wb', buffering=4*1024*1024))
                        offsets = stack.enter_context(prefix.with_suffix('.u64').open('wb'))
                        durations = stack.enter_context(prefix.with_suffix('.f32').open('wb'))
                        offsets.write(struct.pack('<Q', 0))
                        sources[language] = dict(count=0, seconds=0., data=data, offsets=offsets, durations=durations)
                    item = sources[language]
                    base = item['data'].tell()
                    with open(info['records'], 'rb') as f:
                        shutil.copyfileobj(f, item['data'], 4*1024*1024)
                    import numpy as np
                    offsets = np.fromfile(info['offsets'], dtype='<u8')[1:]
                    item['offsets'].write((offsets+base).astype('<u8').tobytes())
                    with open(info['durations'], 'rb') as f:
                        shutil.copyfileobj(f, item['durations'], 4*1024*1024)
                    item['count'] += info['num_files']
                    item['seconds'] += info['duration_hours']*3600
                print('G2P_PACK_MERGED', i+1, '/', len(tasks), flush=True)
                (output/'packing_progress.json').write_text(json.dumps(dict(stage='merging',
                    merged_shards=i+1, total_shards=len(tasks),
                    records=sum(x['count'] for x in sources.values()),
                    elapsed_seconds=time.monotonic()-started), indent=2)+'\n')
        shutil.copyfile(db_path, output/'membership.sqlite')
    specs, duration_rows = [], []
    for language, item in sorted(sources.items()):
        prefix = output/language
        info = dict(format='g2p_records_v1', split='train', diagnostic=diagnostic,
            num_files=item['count'], duration_hours=item['seconds']/3600,
            audio_root=str(Path(audio_root).resolve()), vocabulary_sha256=vocab['sha256'],
            source_sha256=next(iter(fingerprints)), records=str(prefix.with_suffix('.jsonl')),
            offsets=str(prefix.with_suffix('.u64')), durations=str(prefix.with_suffix('.f32')))
        info['record_bytes'] = Path(info['records']).stat().st_size
        for key in ('records', 'offsets', 'durations'):
            info[key+'_sha256'] = sha256_file(info[key])
        descriptor = prefix.with_suffix('.index.json')
        descriptor.write_text(json.dumps(info, indent=2)+'\n')
        name = 'g2p_emilia_'+language
        specs.append(dict(name=name, type='g2p_cache', filelist=str(descriptor),
                          language=language, weight=info['duration_hours']))
        duration_rows.append(dict(name=name, num_files=item['count'],
                                  descriptor_sha256=sha256_file(descriptor)))
    recipe = dict(clean_sources=specs, noise_sources=parent['noise_sources'], rir_sources=parent['rir_sources'],
        g2p=dict(split='train', diagnostic=diagnostic, random_crop=False, max_original_seconds=10.,
                 parent_recipe=str(Path(parent_recipe).resolve()), parent_recipe_sha256=sha256_file(parent_recipe),
                 input_caches=[dict(cache=str(Path(c).resolve()), summary_sha256=sha256_file(Path(c)/'summary.json'))
                               for c in caches]))
    (output/'recipe.yaml').write_text(yaml.safe_dump(recipe, sort_keys=False))
    (output/'duration_index.json').write_text(json.dumps(dict(format='g2p_durations_v1', sources=duration_rows), indent=2)+'\n')
    summary = dict(records=sum(x['count'] for x in sources.values()),
        hours=sum(x['seconds'] for x in sources.values())/3600,
        languages={k:v['count'] for k,v in sources.items()}, diagnostic=diagnostic,
        recipe=str(output/'recipe.yaml'), duration_index=str(output/'duration_index.json'))
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def pack(caches, output, *, parent_recipe, audio_root, vocab_path=DEFAULT_VOCAB,
         diagnostic=False, workers=1, scratch_root=None):
    if workers < 1:
        raise ValueError('workers must be positive')
    if workers == 1:
        return _pack_serial(caches, output, parent_recipe=parent_recipe, audio_root=audio_root,
                            vocab_path=vocab_path, diagnostic=diagnostic)
    return _parallel_pack(caches, output, parent_recipe=parent_recipe, audio_root=audio_root,
                          vocab_path=vocab_path, diagnostic=diagnostic, workers=workers, scratch_root=scratch_root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--parent-recipe', type=Path, default=ROOT/'configs/data/emilia_ovrl340_noise_full.yaml')
    p.add_argument('--audio-root', type=Path, default=Path(DEFAULT_AUDIO))
    p.add_argument('--diagnostic', action='store_true')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--scratch-root', type=Path, default=Path('/tmp'))
    args = p.parse_args()
    print(json.dumps(pack(args.cache, args.output, parent_recipe=args.parent_recipe,
                          audio_root=args.audio_root, diagnostic=args.diagnostic,
                          workers=args.workers, scratch_root=args.scratch_root), indent=2))


if __name__ == '__main__':
    main()
