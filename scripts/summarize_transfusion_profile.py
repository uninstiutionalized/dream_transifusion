"""Summarize completed or in-progress acceptance JSONL and optional NPU kernels."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directories', nargs='+')
    args = p.parse_args()
    print('| Run | Seconds | Batch | Mode | Samples | Mean s | P50 s | P90 s | Audio s/s | AR tokens/s | Peak GiB |')
    print('| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for directory in args.directories:
        root = Path(directory)
        groups = defaultdict(list)
        for path in root.glob('timing_rank*.jsonl'):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row['iteration'] >= 0:
                    groups[(row['seconds'], row['batch'], row['mode'])].append(row)
        for (seconds, batch, mode), rows in sorted(groups.items()):
            times = sorted(x['total_s'] for x in rows)
            ar_s = sum(x.get('ar_generation_s', 0) for x in rows)
            tokens = sum(x['generated_tokens'] for x in rows)
            token_rate = f'{tokens/ar_s:.2f}' if ar_s else '—'
            print(f'| {root.name} | {seconds:g} | {batch} | {mode} | {len(rows)} | '
                  f'{statistics.mean(times):.3f} | {statistics.median(times):.3f} | '
                  f'{times[min(len(times)-1, int((len(times)-1)*.9))]:.3f} | '
                  f'{seconds*batch*len(rows)/sum(times):.3f} | {token_rate} | '
                  f'{max(x["peak_memory_gib"] for x in rows):.2f} |')
        for path in root.glob('trace_rank*/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv'):
            totals, counts = defaultdict(float), defaultdict(int)
            with path.open() as handle:
                for row in csv.DictReader(handle):
                    name = row['Name']
                    totals[name] += float(row['Duration(us)'])
                    counts[name] += 1
            print(json.dumps({'trace': str(path), 'kernels': sum(counts.values()),
                'top_kernels_ms': [{'name': name, 'count': counts[name], 'ms': value/1000}
                                   for name, value in sorted(totals.items(), key=lambda x: x[1], reverse=True)[:12]]}))


if __name__ == '__main__':
    main()
