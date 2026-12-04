#!/usr/bin/env python3
"""Cache Melo phone/tone/language IDs for complete <=10 s utterances.

Input: Emilia metadata JSONL (id/text/language/duration/audio_path) or the audit
records. Output: a fixed-vocabulary cache and an explicit rejected-record log.
This script does not change or crop audio and does not launch model training.
"""
import argparse
from collections import Counter
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from enhance_cfm.melo_phonemes import MeloPhonemeFrontend, eligible_utterance, validate_record


_frontend = None
_verify_audio = False


def init_worker(asset_root, verify_audio):
    global _frontend, _verify_audio
    _frontend = MeloPhonemeFrontend(asset_root)
    _verify_audio = verify_audio


def load_reusable_records(cache, source, frontend):
    """Recover persisted rows, allowing only an incomplete final write.

    Cache files remain untouched. Every recovered row must subsequently match
    the original metadata, and gaps are recomputed instead of skipped.
    """
    reused = {}
    for filename, accepted in (('records.jsonl', True), ('rejected.jsonl', False)):
        with (Path(cache)/filename).open('rb') as handle:
            for raw in handle:
                try:
                    row = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if raw.endswith(b'\n'):
                        raise
                    break
                if row['source'] != str(source.resolve()):
                    raise ValueError('Resume cache belongs to different source metadata')
                if accepted:
                    validate_record(row, frontend.vocab)
                    if row['source_sha256'] != frontend.source_sha256 or not row.get('decoded_duration_verified'):
                        raise ValueError('Resume cache frontend/audio verification differs')
                offset = row['source_byte']
                if offset in reused:
                    raise ValueError(f'Duplicate source byte in resume cache: {offset}')
                reused[offset] = (row, accepted)
    return reused


def process_record(task):
    row, identity, cached = task
    if cached is not None:
        return cached
    duration, language = row.get('duration'), identity['source_language']
    reason = None
    try:
        if duration is None or not eligible_utterance(duration, row.get('text')):
            reason = 'duration_or_empty_text'
            raise ValueError('Require complete 0.5..10s utterance and nonempty transcript')
        audio = row.get('audio_path') or row.get('wav')
        if not audio:
            raise ValueError('Missing audio path')
        identity['audio_path'] = audio
        if _verify_audio:
            import soundfile as sf
            info = sf.info(audio)
            decoded_seconds = info.frames / info.samplerate
            identity['decoded_duration'] = decoded_seconds
            if not eligible_utterance(decoded_seconds, row['text']):
                reason = 'decoded_duration'
                raise ValueError('Decoded whole audio outside 0.5..10s; never crop')
        result = _frontend(row['text'], language)
        validate_record(result, _frontend.vocab)
        if result['phoneme_length'] > int(identity.get('decoded_duration', float(duration))*24000/256):
            reason = 'phoneme_length'
            raise ValueError('Phoneme sequence exceeds whole-utterance Mel length; never truncate text')
        result.update(identity, status='ok', complete_utterance=True,
                      acoustic_condition='noisy_mel', decoded_duration_verified=_verify_audio)
        return result, True
    except Exception as exc:
        return dict(identity, reason=reason or 'frontend_or_input_error',
                    error_type=type(exc).__name__, error=str(exc)), False


def shard_lines(handle, start, end):
    """Own every whole JSONL row whose first byte is in [start, end)."""
    handle.seek(max(0, start - 1))
    if start:
        handle.readline()
    while handle.tell() < end:
        offset = handle.tell()
        raw = handle.readline()
        if not raw:
            break
        yield offset, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', type=Path, nargs='+', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--asset-root', type=Path)
    parser.add_argument('--language', help='Override only if the source has no language column')
    parser.add_argument('--limit', type=int, help='Optional input-row cap; output is labelled partial')
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--reuse-cache', type=Path,
                        help='Read verified persisted rows from a stopped shard; write a new cache')
    parser.add_argument('--verify-audio', action='store_true',
                        help='Read audio headers; require complete decoded duration <=10 s')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error('Require 0 <= shard-index < num-shards')
    if args.num_shards > 1 and len(args.input_jsonl) != 1:
        parser.error('Sharded preprocessing requires one input file')
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.reuse_cache and (len(args.input_jsonl) != 1 or not args.verify_audio):
        parser.error('Cache reuse requires one input file and --verify-audio')
    frontend = MeloPhonemeFrontend(args.asset_root)
    reusable = load_reusable_records(args.reuse_cache, args.input_jsonl[0], frontend) if args.reuse_cache else {}
    reused_count = len(reusable)
    print('MELO_CACHE_REUSE', reused_count, 'workers', args.workers, flush=True)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    counts, languages, sources = Counter(), {}, []
    start, seconds = time.perf_counter(), 0.
    pool = None
    if args.workers > 1:
        pool = multiprocessing.get_context('spawn').Pool(args.workers, initializer=init_worker,
                                                       initargs=(args.asset_root, args.verify_audio))
    else:
        global _frontend, _verify_audio
        _frontend, _verify_audio = frontend, args.verify_audio
    with (out/'records.jsonl').open('w') as good, (out/'rejected.jsonl').open('w') as bad:
        for source in args.input_jsonl:
            digest, source_rows = hashlib.sha256(), 0
            source_stat = source.stat()
            range_start = source_stat.st_size * args.shard_index // args.num_shards
            range_end = source_stat.st_size * (args.shard_index + 1) // args.num_shards
            remaining = None if args.limit is None else args.limit-counts['input']
            def tasks():
                nonlocal source_rows
                with source.open('rb') as handle:
                  for source_byte, raw in shard_lines(handle, range_start, range_end):
                    if remaining is not None and source_rows >= remaining:
                        break
                    digest.update(raw)
                    source_rows += 1
                    row = json.loads(raw)
                    duration = row.get('duration')
                    language = row.get('language') or args.language
                    identity = dict(id=row.get('id'), source=str(source.resolve()),
                                    source_line=source_rows, source_language=language,
                                    source_byte=source_byte, shard_index=args.shard_index,
                                    duration=duration, text=row.get('text'))
                    if 'dataset' in row:
                        identity['dataset'] = row['dataset']
                    cached = reusable.pop(source_byte, None)
                    if cached is not None:
                        old = cached[0]
                        if any(old.get(k) != v for k, v in identity.items()):
                            raise ValueError(f'Resume metadata identity changed at byte {source_byte}')
                        if 'audio_path' in old and old['audio_path'] != (row.get('audio_path') or row.get('wav')):
                            raise ValueError(f'Resume audio identity changed at byte {source_byte}')
                    yield row, identity, cached
            results = pool.imap(process_record, tasks(), chunksize=16) if pool else map(process_record, tasks())
            for result, accepted in results:
                counts['input'] += 1
                if accepted:
                    good.write(json.dumps(result, ensure_ascii=False)+'\n')
                    counts['accepted'] += 1
                    duration = result.get('decoded_duration', float(result['duration']))
                    seconds += duration
                    group = languages.setdefault(result['language'], dict(count=0, seconds=0.))
                    group['count'] += 1
                    group['seconds'] += duration
                else:
                    counts['rejected'] += 1
                    counts['rejected_'+result['reason']] += 1
                    bad.write(json.dumps(result, ensure_ascii=False)+'\n')
                if counts['input'] % 100 == 0:
                    good.flush()
                    bad.flush()
                    print('MELO_CACHE', dict(counts), flush=True)
            final_stat = source.stat()
            if (final_stat.st_size, final_stat.st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
                raise RuntimeError(f'Input metadata changed during processing: {source}')
            sources.append(dict(path=str(source.resolve()), consumed_lines=source_rows,
                                consumed_bytes_sha256=digest.hexdigest(),
                                range_start=range_start, range_end=range_end,
                                source_size=source_stat.st_size, source_mtime_ns=source_stat.st_mtime_ns))
            if args.limit is not None and counts['input'] >= args.limit:
                break
    if pool:
        pool.close()
        pool.join()
    if reusable:
        raise ValueError('Resume cache has records outside the requested metadata/shard')
    report = dict(frontend=frontend.version, counts=dict(counts), languages=languages,
                  hours=seconds/3600, input_sources=sources, partial=args.limit is not None,
                  num_shards=args.num_shards, shard_index=args.shard_index,
                  workers=args.workers, resumed_records=reused_count,
                  reuse_cache=str(args.reuse_cache.resolve()) if args.reuse_cache else None,
                  decoded_duration_verified=args.verify_audio,
                  source_sha256=frontend.source_sha256,
                  vocabulary_sha256=frontend.vocab['sha256'],
                  elapsed_seconds=time.perf_counter()-start,
                  training_started=False, condition_source='existing_clean_transcript',
                  warning='G2P coverage is not human-verified pronunciation accuracy')
    (out/'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print('MELO_CACHE_COMPLETE', json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
