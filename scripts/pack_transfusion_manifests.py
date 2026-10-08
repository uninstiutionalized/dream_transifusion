#!/usr/bin/env python3
"""Pack large JSON filelists without changing their membership or order."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import yaml


def pack(source, output):
    content = json.loads(Path(source).read_text())
    name = Path(source).stem
    descriptor = output / f'{name}.packed.json'
    data_path, offset_path = output / f'{name}.paths', output / f'{name}.offsets'
    if descriptor.exists():
        previous = json.loads(descriptor.read_text())
        if previous['source_sha256'] != hashlib.sha256(Path(source).read_bytes()).hexdigest():
            raise ValueError(f'Source changed: {source}')
        return str(descriptor)
    offset = 0
    with data_path.open('wb') as data, offset_path.open('wb') as offsets:
        offsets.write(struct.pack('<Q', 0))
        for path in content['files']:
            raw = path.encode('utf-8')
            data.write(raw)
            offset += len(raw)
            offsets.write(struct.pack('<Q', offset))
    info = {key: value for key, value in content.items() if key != 'files'}
    info.update(format='packed_paths_v1', num_files=len(content['files']), path_bytes=str(data_path),
        offsets_u64le=str(offset_path), source_manifest=str(source),
        source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest())
    descriptor.write_text(json.dumps(info, indent=2) + '\n')
    print('PACKED', name, len(content['files']), offset, flush=True)
    return str(descriptor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text())
    mapping = {}
    for spec in config['clean_sources']:
        if spec['name'].startswith('emilia_'):
            mapping[spec['filelist']] = pack(spec['filelist'], args.output)
    (args.output / 'mapping.json').write_text(json.dumps(mapping, indent=2) + '\n')


if __name__ == '__main__':
    main()
