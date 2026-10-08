"""Spawn-safe, read-only path indexes for multi-million-file corpora."""
from __future__ import annotations

import json
import mmap
import struct
from collections.abc import Sequence
from pathlib import Path


class PackedRelativePaths(Sequence):
    def __init__(self, descriptor):
        self.descriptor = str(Path(descriptor).resolve())
        self.info = json.loads(Path(self.descriptor).read_text())
        if self.info['format'] != 'packed_paths_v1':
            raise ValueError(f'Unsupported path index: {self.descriptor}')
        self.count = int(self.info['num_files'])
        self.data_path = Path(self.info['path_bytes'])
        self.offset_path = Path(self.info['offsets_u64le'])
        if self.count <= 0 or self.offset_path.stat().st_size != (self.count + 1) * 8:
            raise ValueError(f'Invalid path offsets: {self.offset_path}')
        self._data = self._offsets = None

    def __len__(self):
        return self.count

    def _open(self):
        if self._data is None:
            with self.data_path.open('rb') as handle:
                self._data = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            with self.offset_path.open('rb') as handle:
                self._offsets = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            first = struct.unpack_from('<Q', self._offsets, 0)[0]
            last = struct.unpack_from('<Q', self._offsets, self.count * 8)[0]
            if first != 0 or last != len(self._data):
                raise ValueError(f'Invalid packed path length: {self.descriptor}')

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        self._open()
        start, end = struct.unpack_from('<QQ', self._offsets, index * 8)
        if not 0 <= start < end <= len(self._data):
            raise ValueError(f'Invalid path offset at {index}: {self.descriptor}')
        return self._data[start:end].decode('utf-8')

    def __reduce__(self):
        return type(self), (self.descriptor,)

    def __del__(self):
        for name in ('_data', '_offsets'):
            handle = getattr(self, name, None)
            if handle is not None:
                handle.close()
