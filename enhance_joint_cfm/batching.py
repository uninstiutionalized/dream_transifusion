"""Duration-sorted batches over the existing weighted, with-replacement mix.

No audio or tensor imports: the sampler reads compact duration maps in the main
process. Workers receive explicit (source, file) indices and decode only those
files. Sorting changes order, never the language/source sampling probabilities.
"""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import struct
from pathlib import Path


class PackedDurations:
    def __init__(self, path, count):
        self.path = str(Path(path).resolve())
        self.count = int(count)
        if self.count <= 0 or Path(self.path).stat().st_size != self.count * 4:
            raise ValueError(f'Invalid float32 duration index: {self.path}')
        self._data = None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self._data is None:
            with open(self.path, 'rb') as handle:
                self._data = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        value = struct.unpack_from('<f', self._data, index * 4)[0]
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'Invalid duration at {self.path}:{index}: {value}')
        return value

    def __reduce__(self):
        return type(self), (self.path, self.count)

    def __del__(self):
        data = getattr(self, '_data', None)
        if data is not None:
            data.close()


def load_duration_tables(index_path, specs):
    info = json.loads(Path(index_path).read_text())
    if info['format'] != 'ordered_durations_f32le_v1':
        raise ValueError(f'Unsupported duration index: {index_path}')
    rows = {row['name']: row for row in info['sources']}
    if len(rows) != len(info['sources']) or set(rows) != {s['name'] for s in specs}:
        raise ValueError('Duration index source membership differs from clean recipe')
    tables = []
    for spec in specs:
        row = rows[spec['name']]
        manifest = json.loads(Path(spec['filelist']).read_text())
        if (manifest.get('format') != 'packed_paths_v1'
                or row['filelist'] != str(Path(spec['filelist']).resolve())
                or row['num_files'] != manifest['num_files']
                or row['source_sha256'] != manifest['source_sha256']):
            raise ValueError(f'Duration index no longer matches manifest: {spec["name"]}')
        tables.append(PackedDurations(row['durations_f32le'], row['num_files']))
    return tables


class EffectiveFrameSampler:
    """Map the same CFM global batch onto fewer physical ranks without redrawing.

    Four ranks each consume two of the eight reference rank batches. Ticket
    seeds and consumed cursors are identical to eight-rank sampling; prefetch
    never advances the checkpoint cursor. Each yielded list is one update.
    """
    def __init__(self, durations, weights, *, reference_world_size=8, world_size=8,
                 rank=0, **kwargs):
        from enhance_cfm.batching import FrameSampler
        if not 0 <= rank < world_size or world_size > reference_world_size:
            raise ValueError('Physical world size must be between 1 and reference_world_size')
        # For a non-reference continuation (for example 8 -> 6), sample
        # directly with the physical world. This keeps one sampler batch and
        # one optimizer update per step, avoiding synthetic batch merging.
        if world_size != reference_world_size:
            self.accumulation = 1
            virtual_world_size = world_size
            virtual = [rank]
        else:
            self.accumulation = 1
            virtual_world_size = reference_world_size
            virtual = [rank]
        # FrameSampler requires its random window to divide the active world.
        if kwargs.get('window_samples', 0) % virtual_world_size:
            kwargs['window_samples'] = (kwargs['window_samples'] // virtual_world_size) * virtual_world_size
        self.samplers = [FrameSampler(durations, weights, world_size=virtual_world_size,
            rank=virtual_rank, **kwargs) for virtual_rank in virtual]

    def __iter__(self):
        iterators = [iter(sampler) for sampler in self.samplers]
        while True:
            batches = []
            try:
                for i in range(self.accumulation):
                    # Consume each virtual sampler once, then continue from
                    # the first sampler when a rank has fewer virtual ranks.
                    batches.append(next(iterators[i % len(iterators)]))
            except StopIteration:
                return
            yield [ticket for batch in batches for ticket in batch]

    def close(self):
        for sampler in self.samplers:
            sampler.close()


def reference_batch_slices(samples, accumulation, max_frames, *, frame_budget):
    """Recover the original FrameSampler batches; never subdivide for memory.

    FrameSampler gives every reference rank the same number of utterances.
    EffectiveFrameSampler concatenates exactly reference_world/physical_world
    of these batches, so their original boundaries are equal-sized slices.
    """
    if min(samples, accumulation, max_frames, frame_budget) <= 0:
        raise ValueError('Expected equal, nonempty reference-rank batches')
    # A resumed sampler can yield an odd utterance count after combining
    # virtual batches.  Keep the two slices as balanced as possible.
    size = (samples + accumulation - 1) // accumulation
    if size <= 0:
        raise ValueError('Expected equal, nonempty reference-rank batches')
    return [(i * size, min((i + 1) * size, samples))
            for i in range(accumulation) if i * size < samples]


def data_signature(cfg):
    """Bind a consumed cursor to the actual recipe/index and sampling parameters."""
    h = hashlib.sha256()
    for key in ('config', 'duration_index'):
        h.update(Path(cfg['data'][key]).read_bytes())
    h.update(json.dumps({'seed': cfg['seed'], 'batch': {k: v for k, v in cfg['batch'].items()
        if not k.startswith('micro_')}}, sort_keys=True).encode())
    return h.hexdigest()
