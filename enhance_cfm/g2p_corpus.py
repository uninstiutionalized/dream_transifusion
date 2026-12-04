"""Spawn-safe, indexed G2P cache; no frontend dependencies in training workers."""
import hashlib
import json
import mmap
from pathlib import Path
import struct

from .melo_phonemes import DEFAULT_VOCAB, eligible_utterance, load_vocabulary, validate_record


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class G2PRecords:
    def __init__(self, descriptor):
        self.descriptor = str(Path(descriptor).resolve())
        self.info = json.loads(Path(descriptor).read_text())
        if self.info['format'] != 'g2p_records_v1' or self.info['split'] != 'train':
            raise ValueError('Training requires a g2p_records_v1 train cache')
        self.count = self.info['num_files']
        if self.count <= 0 or Path(self.info['offsets']).stat().st_size != (self.count + 1)*8:
            raise ValueError('Invalid G2P record offsets')
        if Path(self.info['records']).stat().st_size != self.info['record_bytes']:
            raise ValueError('G2P cache size changed after packing')
        self._data = self._offsets = None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self._data is None:
            with open(self.info['records'], 'rb') as f:
                self._data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            with open(self.info['offsets'], 'rb') as f:
                self._offsets = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        start, end = struct.unpack_from('<QQ', self._offsets, index * 8)
        if not 0 <= start < end <= len(self._data):
            raise ValueError('Invalid G2P record offset')
        return json.loads(self._data[start:end])

    def __reduce__(self):
        return type(self), (self.descriptor,)

    def __del__(self):
        for name in ('_data', '_offsets'):
            handle = getattr(self, name, None)
            if handle is not None:
                handle.close()


def validate_training_record(record, *, audio_root, vocabulary, path_resolver=None):
    validate_record(record, vocabulary)
    if (record.get('status') != 'ok' or not record.get('complete_utterance')
            or not record.get('decoded_duration_verified')
            or not eligible_utterance(record.get('decoded_duration'), record.get('text'))):
        raise ValueError('Require verified complete 0.5..10s G2P audio and transcript')
    resolve = path_resolver or (lambda p: Path(p).resolve())
    path = resolve(record['audio_path'])
    if not path.is_relative_to(resolve(audio_root)):
        raise ValueError(f'Audio outside the selected Emilia training root: {path}')
    if record.get('dataset', 'Emilia') != 'Emilia':
        raise ValueError('Audit/validation data cannot enter the G2P training corpus')
    # The CFM must never silently truncate a fast transcript.
    if record['phoneme_length'] > int(record['decoded_duration'] * 24000 / 256):
        raise ValueError('Phoneme sequence exceeds whole-utterance Mel length')
    return path


def load_g2p_duration_tables(index_path, specs, *, vocab_path=DEFAULT_VOCAB,
                             audio_root, diagnostic=False, verify_hashes=True, source_sha256=None):
    from enhance_joint_cfm.batching import PackedDurations
    index = json.loads(Path(index_path).read_text())
    if index['format'] != 'g2p_durations_v1':
        raise ValueError('G2P requires its own whole-utterance duration index')
    rows = {r['name']: r for r in index['sources']}
    if len(rows) != len(index['sources']) or set(rows) != {s['name'] for s in specs}:
        raise ValueError('G2P recipe/duration membership mismatch')
    vocab = load_vocabulary(vocab_path)
    fingerprints = set()
    tables = []
    for spec in specs:
        cache = G2PRecords(spec['filelist'])
        info, row = cache.info, rows[spec['name']]
        if (row['descriptor_sha256'] != sha256_file(spec['filelist'])
                or row['num_files'] != len(cache)
                or info['vocabulary_sha256'] != vocab['sha256']
                or (source_sha256 is not None and info['source_sha256'] != source_sha256)
                or Path(info['audio_root']).resolve() != Path(audio_root).resolve()
                or (info['diagnostic'] and not diagnostic)):
            raise ValueError('G2P cache protocol changed, or diagnostic cache used for formal training')
        for key, digest_key in [('records', 'records_sha256'), ('offsets', 'offsets_sha256'),
                                ('durations', 'durations_sha256')]:
            if verify_hashes and sha256_file(info[key]) != info[digest_key]:
                raise ValueError(f'Modified G2P {key}: {info[key]}')
        for i in sorted({0, len(cache)//2, len(cache)-1}):
            validate_training_record(cache[i], audio_root=audio_root, vocabulary=vocab)
        fingerprints.add(info['source_sha256'])
        tables.append(PackedDurations(info['durations'], len(cache)))
    if len(fingerprints) != 1:
        raise ValueError('Mixed G2P frontend resource versions in training recipe')
    return tables
