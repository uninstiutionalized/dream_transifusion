"""Build one reproducible language/duration-stratified URGENT200 manifest."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

from .queue import ROOT, atomic_json, read

DATA = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1')


def keyed(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        key, value = line.split(maxsplit=1)
        if key in result:
            raise ValueError(f'Duplicate ID {key} in {path}')
        result[key] = value
    return result


def choose(rows, count=200, seed=20261201):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['language'], row['duration'] > 10)].append(row)
    if count > len(rows) or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Invalid source population')
    quotas = {key: count * len(value) / len(rows) for key, value in groups.items()}
    sizes = {key: math.floor(value) for key, value in quotas.items()}
    for key in sorted(groups, key=lambda k: (-(quotas[k] - sizes[k]), k))[:count-sum(sizes.values())]:
        sizes[key] += 1
    rng = random.Random(seed)
    chosen = []
    for key in sorted(groups):
        chosen.extend(rng.sample(sorted(groups[key], key=lambda r: r['id']), sizes[key]))
    return sorted(chosen, key=lambda r: r['id'])


def materialize(manifest, output):
    """Only symlinks; source audio is neither rescaled nor recropped."""
    output = Path(output)
    for name in ('noisy', 'clean', 'asr'):
        (output / name).mkdir(parents=True, exist_ok=True)
    rows = manifest['rows']
    for row in rows:
        for name in ('noisy', 'clean'):
            source = Path(row[name])
            if not source.is_file():
                raise FileNotFoundError(source)
            link = output / name / (row['id'] + source.suffix)
            if link.is_symlink():
                if link.resolve() != source.resolve():
                    raise ValueError(f'Conflicting dataset link {link}')
            elif link.exists():
                raise FileExistsError(link)
            else:
                link.symlink_to(source)
    for name, key in [('wav.scp', 'noisy'), ('text', 'text'), ('utt2lang', 'language')]:
        (output / 'asr' / name).write_text(''.join(f"{r['id']} {r[key]}\n" for r in rows))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'configs/evaluation/urgent200_manifest.json')
    p.add_argument('--seed', type=int, default=20261201)
    args = p.parse_args()
    if args.output.exists():
        print(json.dumps(read(args.output)['summary'], ensure_ascii=False))
        return
    import soundfile as sf
    labels = DATA / 'nonblind_with_label/data/non_blind'
    texts, languages = keyed(labels / 'text'), keyed(labels / 'utt2lang')
    paths = sorted((DATA / 'nonblind_test_noisy').glob('fileid_*.flac'))
    if len(paths) != 1023:
        raise ValueError(f'Expected 1023 URGENT inputs, found {len(paths)}')
    rows = []
    for path in paths:
        clean = DATA / 'nonblind_with_label/simulation_non_blind/clean/0' / path.name
        ni, ci = sf.info(path), sf.info(clean)
        if abs(ni.duration-ci.duration) > .001:
            raise ValueError(f'Pair duration mismatch: {path.stem}')
        rows.append(dict(id=path.stem, noisy=str(path), clean=str(clean),
                         duration=ni.duration, sample_rate=ni.samplerate, frames=ni.frames,
                         language=languages[path.stem], text=texts[path.stem]))
    selected = choose(rows, seed=args.seed)
    selected_ids = {r['id'] for r in selected}
    summary = dict(count=len(selected), seconds=sum(r['duration'] for r in selected),
                   languages=dict(Counter(r['language'] for r in selected)),
                   at_most_10s=sum(r['duration'] <= 10 for r in selected),
                   over_10s=sum(r['duration'] > 10 for r in selected))
    result = dict(version=1, name='urgent2026_validation200_v1', seed=args.seed,
                  selection='proportional strata: language x duration<=10s/>10s; largest remainder',
                  source_count=1023, source_text_sha256=hashlib.sha256((labels/'text').read_bytes()).hexdigest(),
                  usage='training monitoring; full URGENT1023 is no longer an independent holdout',
                  summary=summary, rows=selected,
                  remaining_ids=[r['id'] for r in rows if r['id'] not in selected_ids])
    atomic_json(args.output, result)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
