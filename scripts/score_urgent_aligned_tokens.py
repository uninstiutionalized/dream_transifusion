#!/usr/bin/env python3
"""Exact token accuracy using identically windowed Dream and oracle outputs."""
import argparse
import json
from pathlib import Path


def score(predicted_dir, gt_dir):
    pred = {p.name: p for p in Path(predicted_dir).glob('shard*/fileid_*.tokens.json')}
    gt = {p.name: p for p in Path(gt_dir).glob('shard*/fileid_*.tokens.json')}
    if len(pred) != 1023 or set(pred) != set(gt):
        raise ValueError('Expected identical sets of 1023 predicted and GT files')
    correct = total = chunks = 0
    rows = []
    for name in sorted(pred):
        a = json.loads(pred[name].read_text()).get('chunks')
        b = json.loads(gt[name].read_text()).get('chunks')
        if not a or not b or len(a) != len(b):
            raise ValueError(f'{name}: incomplete window capture')
        file_correct = file_total = 0
        for x, y in zip(a, b):
            for key in ('start_sample', 'valid_samples', 'sample_rate', 'window_samples'):
                if x[key] != y[key]:
                    raise ValueError(f'{name}: incompatible {key}')
            if len(x['token_ids']) != len(y['token_ids']):
                raise ValueError(f'{name}: unequal token lengths; refusing prefix truncation')
            n = len(y['token_ids'])
            c = sum(i == j for i, j in zip(x['token_ids'], y['token_ids']))
            file_correct += c
            file_total += n
            chunks += 1
        correct += file_correct
        total += file_total
        rows.append(dict(id=name.removesuffix('.tokens.json'), correct=file_correct,
                         tokens=file_total, accuracy=file_correct/file_total))
    return dict(files=len(pred), chunks=chunks, correct_tokens=correct, compared_tokens=total,
                token_accuracy=correct/total, per_file=rows,
                definition='Exact position accuracy over valid matching inference windows; overlap counted per window')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inference-dir', type=Path, required=True)
    parser.add_argument('--gt-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = score(args.inference_dir, args.gt_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k != 'per_file'})
