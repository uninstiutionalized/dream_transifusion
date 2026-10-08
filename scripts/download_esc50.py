#!/usr/bin/env python3
"""Download pinned ashraq/esc50 parquet shards, with range and SHA256 checks."""
import concurrent.futures
import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/ESC-50/hf')
REVISION = 'e3e2a63ffff66b9a9735524551e3818e96af03ee'
SHARDS = [
    ('train-00000-of-00002-2f1ab7b824ec751f.parquet', 386533721, '01fafd618bad0813b1c844466c35d0aea4ee02aeb0ffcde6e012ca48dcd38dbb'),
    ('train-00001-of-00002-27425e5c1846b494.parquet', 386787270, '57786179368a444868a98430314ce762876e170bed9636845773762b9e3ad62d'),
]


def download_shard(shard):
    name, size, digest = shard
    destination = ROOT / name
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == digest:
        print('VERIFIED', name, flush=True)
        return
    parts = ROOT / (name + '.parts')
    parts.mkdir(parents=True, exist_ok=True)

    def part(index):
        start, end = size * index // 16, size * (index + 1) // 16 - 1
        path = parts / f'{index:02d}'
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        failures = 0
        while True:
            present = path.stat().st_size if path.exists() else 0
            if present == end - start + 1:
                print('PART_OK', name, index, flush=True)
                return path
            request_start = start + present
            request_end = min(end, request_start + 4 * 1024 * 1024 - 1)
            url = f'https://huggingface.co/datasets/ashraq/esc50/resolve/{REVISION}/data/{name}?part={index}&start={request_start}'
            request = urllib.request.Request(url, headers={'Range': f'bytes={request_start}-{request_end}'})
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {request_start}-{request_end}/{size}':
                        raise ValueError(f'Unexpected range response {response.status}, {response.headers.get("Content-Range")}')
                    with path.open('ab') as handle:
                        shutil.copyfileobj(response, handle, length=1024 * 1024)
                if path.stat().st_size != request_end - start + 1:
                    raise ValueError(f'Incomplete range {index}')
                failures = 0
            except Exception:
                failures += 1
                if failures == 10:
                    raise
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        paths = list(pool.map(part, range(16)))
    sha = hashlib.sha256()
    temp = destination.with_suffix('.download')
    with temp.open('wb') as handle:
        for path in paths:
            with path.open('rb') as source:
                while chunk := source.read(1024 * 1024):
                    sha.update(chunk)
                    handle.write(chunk)
    if sha.hexdigest() != digest:
        raise ValueError(f'SHA256 mismatch: {name}')
    temp.replace(destination)
    print('VERIFIED', name, size, digest, flush=True)


if __name__ == '__main__':
    ROOT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download_shard, SHARDS))
