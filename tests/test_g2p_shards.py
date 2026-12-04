"""Byte sharding must neither lose nor repeat multilingual JSONL records."""
import io
import json

import pytest

from scripts.prepare_melo_phonemes import shard_lines
from scripts.pack_g2p_training_cache import validate_shard_coverage


@pytest.mark.parametrize('final_newline', [False, True])
def test_byte_partitions_preserve_every_record(final_newline):
    data = '\n'.join(json.dumps({'id': i, 'text': '你好é'*(i+1)}, ensure_ascii=False)
                     for i in range(9)).encode()
    data += b'\n' if final_newline else b''
    expected = list(shard_lines(io.BytesIO(data), 0, len(data)))
    for count in (1, 2, 3, 13, len(data)+1):
        actual = [row for i in range(count) for row in
                  shard_lines(io.BytesIO(data), len(data)*i//count, len(data)*(i+1)//count)]
        assert actual == expected


def test_packing_requires_complete_unique_shards():
    summaries = [dict(num_shards=3, shard_index=i, input_sources=[dict(path='metadata.jsonl',
        source_size=100, source_mtime_ns=123, range_start=100*i//3, range_end=100*(i+1)//3)])
        for i in range(3)]
    validate_shard_coverage(summaries)
    with pytest.raises(ValueError, match='Incomplete'):
        validate_shard_coverage(summaries[:2])
    with pytest.raises(ValueError, match='duplicate'):
        validate_shard_coverage(summaries+[summaries[0]])
    summaries[1]['input_sources'][0]['source_mtime_ns'] += 1
    with pytest.raises(ValueError, match='changed'):
        validate_shard_coverage(summaries)
