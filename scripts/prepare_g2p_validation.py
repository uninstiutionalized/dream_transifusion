#!/usr/bin/env python3
"""Cache full-utterance URGENT200 reference phonemes, separate from training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enhance_cfm.melo_phonemes import MeloPhonemeFrontend


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=ROOT/'configs/evaluation/urgent200_manifest.json')
    p.add_argument('--asset-root', type=Path)
    p.add_argument('--output', type=Path, default=ROOT/'runs/g2p_urgent200/phonemes.json')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    frontend = MeloPhonemeFrontend(args.asset_root)
    rows = json.loads(args.manifest.read_text())['rows']
    if len(rows) != 200 or len({r['id'] for r in rows}) != 200:
        raise ValueError('Require the fixed 200 unique URGENT examples')
    records = {}
    for row in rows:
        if row['duration'] > 40.:
            raise ValueError('G2P whole-utterance validation exceeds positional capacity')
        result = frontend(row['text'], row['language'])
        if result['phoneme_length'] > int(row['duration']*24000/256):
            raise ValueError(f'Phonemes exceed Mel length: {row["id"]}')
        records[row['id']] = result
        if len(records) % 25 == 0:
            print('G2P_VALIDATION', len(records), '/', len(rows), flush=True)
    payload = dict(split='validation', manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                   vocabulary_sha256=frontend.vocab['sha256'], source_sha256=frontend.source_sha256,
                   protocol='whole_utterance_oracle_transcript', records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(payload, handle, ensure_ascii=False)
        handle.write('\n')
    print('G2P_VALIDATION_READY', args.output, len(records), flush=True)


if __name__ == '__main__':
    main()
