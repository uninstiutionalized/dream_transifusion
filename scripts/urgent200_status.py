#!/usr/bin/env python3
"""Summarize queued validation milestones without loading any models."""
from collections import Counter
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from urgent_validation.queue import absolute, read, settings

counts = Counter()
rows = []
cancelled = []
for path in sorted(absolute(settings()['queue_dir']).glob('*.json')):
    spec = read(path)
    if spec.get('cancelled'):
        cancelled.append(dict(training_dir=spec['training_dir'], update=spec['update'],
                              reason=spec.get('cancel_reason')))
        continue
    state_path = Path(spec['output'])/'state.json'
    state = read(state_path) if state_path.exists() else {'status': 'queued'}
    counts[state['status']] += 1
    row = dict(training_dir=spec['training_dir'], update=spec['update'], status=state['status'],
               stage=state.get('stage'), device=state.get('device'), output=spec['output'])
    output = Path(spec['output'])
    row['audio_count'] = len(list((output/'audio').glob('fileid_*.wav')))
    row['expected_count'] = spec.get('diagnostic_limit') or 200
    transcripts = output/'metrics/urgent2026/transcripts.jsonl'
    if transcripts.exists():
        # Count distinct completed rows while ASR may be appending a last line.
        ids = set()
        for line in transcripts.read_text().splitlines():
            try:
                ids.add(json.loads(line)['utt_id'])
            except (json.JSONDecodeError, KeyError):
                continue
        row['asr_count'] = len(ids)
    if state.get('started_at'):
        row['elapsed_seconds'] = round(state.get('finished_at', time.time()) - state['started_at'], 1)
    if state['status'] == 'complete':
        row['scores'] = read(Path(spec['output'])/'metrics_summary.json')['scores']
    if state.get('error'):
        row['error'] = state['error']
    rows.append(row)
print(json.dumps({'counts': dict(counts), 'jobs': rows, 'cancelled': cancelled}, indent=2, ensure_ascii=False))
