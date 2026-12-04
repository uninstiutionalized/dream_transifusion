"""Resume interrupted caches without losing rows or changing pronunciation."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.prepare_melo_phonemes import load_reusable_records


def test_recovery_only_tolerates_unfinished_final_write(tmp_path):
    source = tmp_path/'source.jsonl'
    row = dict(source=str(source), source_byte=0)
    (tmp_path/'records.jsonl').write_text('')
    rejected = tmp_path/'rejected.jsonl'
    rejected.write_text(json.dumps(row)+'\n{"source')
    assert load_reusable_records(tmp_path, source, SimpleNamespace()) == {0: (row, False)}
    rejected.write_text(json.dumps(row)+'\n'+json.dumps(row)+'\n')
    with pytest.raises(ValueError, match='Duplicate'):
        load_reusable_records(tmp_path, source, SimpleNamespace())
    rejected.write_text('{broken}\n'+json.dumps(row)+'\n')
    with pytest.raises(json.JSONDecodeError):
        load_reusable_records(tmp_path, source, SimpleNamespace())


def test_german_parallel_resume_equals_serial_with_a_gap(tmp_path):
    root = Path(__file__).resolve().parents[1]
    metadata = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/'
                    'sense_emilia_selected_20261005/prepared/metadata/DE.jsonl')
    if not metadata.is_file():
        pytest.skip('Requires local Emilia German metadata/audio')
    eligible, rejected = [], []
    with metadata.open() as handle:
        for raw in handle:
            row = json.loads(raw)
            bucket = eligible if .5 <= row['duration'] <= 10 else rejected
            if len(bucket) < 8:
                bucket.append(row)
            if len(eligible) == 8 and len(rejected) >= 4:
                break
    source = tmp_path/'DE.jsonl'
    source.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in eligible+rejected[:4]))
    base = [sys.executable, str(root/'scripts/prepare_melo_phonemes.py'),
            '--input-jsonl', str(source), '--verify-audio']

    def run(name, *extra):
        result = subprocess.run(base+['--output-dir', str(tmp_path/name), *extra],
                                capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stdout+result.stderr

    run('serial')
    run('partial', '--limit', '7')
    good = tmp_path/'partial/records.jsonl'
    rows = good.read_text().splitlines(keepends=True)
    assert len(rows) >= 3
    # Simulate one missing record and an interrupted final JSON write.
    good.write_text(''.join(rows[:1]+rows[2:])+'{"phone_ids": [')
    run('resumed', '--reuse-cache', str(tmp_path/'partial'), '--workers', '4')
    for filename in ('records.jsonl', 'rejected.jsonl'):
        assert (tmp_path/'serial'/filename).read_bytes() == (tmp_path/'resumed'/filename).read_bytes()
    serial = json.loads((tmp_path/'serial/summary.json').read_text())
    resumed = json.loads((tmp_path/'resumed/summary.json').read_text())
    for key in ('counts', 'hours', 'input_sources', 'source_sha256', 'vocabulary_sha256'):
        assert resumed[key] == serial[key]
    assert resumed['resumed_records'] == 6
