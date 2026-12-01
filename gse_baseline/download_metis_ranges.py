"""Download pinned official Metis dependencies with verified resumable ranges.

Some proxies truncate large streams without raising a read error. Each bounded
range is checked before acceptance, and the assembled file must match HF's LFS
SHA-256. A partial or HTML response is never published as a model file.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import requests

from download_hf_weights import FILES, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--proxy', default='http://127.0.0.1:7890')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    proxies = {'http': args.proxy, 'https': args.proxy}
    hosts = ['https://hf-mirror.com', 'https://huggingface.co']
    files = []
    for group, folder in [('metis-se', 'metis'), ('metis-codecs', 'maskgct'),
                          ('metis-encoder', 'w2v-bert-2.0')]:
        repo, names = FILES[group]
        for host in hosts:
            try:
                r = requests.get(f'{host}/api/models/{repo}?blobs=true', proxies=proxies, timeout=30)
                r.raise_for_status()
                info = r.json()
                break
            except Exception as exc:
                print('METADATA_RETRY', repo, host, type(exc).__name__, flush=True)
        else:
            raise RuntimeError(f'Cannot obtain metadata for {repo}')
        for name in names:
            entry = next(f for f in info['siblings'] if f['rfilename'] == name)
            files.append(dict(repo=repo, revision=info['sha'], file=name,
                              path=str((args.output_root/folder/name).resolve()),
                              size=entry['size'], sha256=entry.get('lfs', {}).get('sha256'),
                              git_blob=entry.get('blobId')))
    manifest = args.output_root/'metis_bundle_manifest.json'
    manifest.write_text(json.dumps({'status':'downloading', 'files':files}, indent=2)+'\n')
    chunk_bytes = 16 * 1024 * 1024

    def download_range(item, start, end):
        dest = Path(item['path'])
        parts = dest.parent/('.'+dest.name+'.ranges')
        parts.mkdir(parents=True, exist_ok=True)
        part = parts/f'{start:012d}-{end:012d}'
        if part.exists() and part.stat().st_size == end-start+1:
            return part
        for attempt in range(8):
            host = hosts[min(attempt, 1)]
            # Vary the resolver query to bypass cached expired CDN signatures.
            url = f"{host}/{item['repo']}/resolve/{item['revision']}/{item['file']}?download=true&part={start}&attempt={attempt}"
            try:
                with requests.get(url, proxies=proxies, headers={'Range':f'bytes={start}-{end}'},
                                  timeout=(15, 30), stream=True) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        expected = f"bytes {start}-{end}/{item['size']}"
                        if response.headers.get('Content-Range') != expected:
                            raise ValueError('Incorrect HTTP Content-Range')
                    elif start != 0 or end+1 != item['size']:
                        raise ValueError('Server ignored bounded range')
                    received = 0
                    with part.with_suffix('.tmp').open('wb') as handle:
                        for block in response.iter_content(1024 * 1024):
                            received += len(block)
                            if received > end-start+1:
                                raise ValueError('Range exceeded requested size')
                            handle.write(block)
                    if received != end-start+1:
                        raise ValueError(f'Truncated range: {received}')
                    part.with_suffix('.tmp').replace(part)
                    return part
            except Exception as exc:
                print('RANGE_RETRY', item['repo'], item['file'], start, attempt,
                      type(exc).__name__, flush=True)
        raise RuntimeError(f"Download failed: {item['file']} bytes {start}-{end}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for item in files:
            dest = Path(item['path'])
            if dest.is_file() and dest.stat().st_size == item['size'] and (
                    not item['sha256'] or sha256(dest) == item['sha256']):
                item['status'] = 'verified'
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            for start in range(0, item['size'], chunk_bytes):
                end = min(item['size'], start+chunk_bytes)-1
                jobs[pool.submit(download_range, item, start, end)] = item
        for i, job in enumerate(as_completed(jobs), 1):
            job.result()
            if i % 10 == 0 or i == len(jobs):
                print('RANGES', i, '/', len(jobs), flush=True)
    for item in files:
        if item.get('status') == 'verified':
            continue
        dest = Path(item['path'])
        parts = dest.parent/('.'+dest.name+'.ranges')
        assembled = dest.with_suffix(dest.suffix+'.partial')
        with assembled.open('wb') as out:
            for part in sorted(parts.glob('[0-9]*')):
                if part.suffix == '.tmp':
                    continue
                with part.open('rb') as handle:
                    for block in iter(lambda:handle.read(8*1024*1024), b''):
                        out.write(block)
        digest = sha256(assembled)
        if assembled.stat().st_size != item['size'] or (item['sha256'] and digest != item['sha256']):
            raise RuntimeError(f'Final checksum mismatch: {dest}')
        if not item['sha256'] and item['git_blob']:
            data = assembled.read_bytes()
            git_hash = hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
            if git_hash != item['git_blob']:
                raise RuntimeError(f'Git blob checksum mismatch: {dest}')
        assembled.replace(dest)
        item.update(status='verified', sha256=digest)
        print('VERIFIED', dest, item['size'], digest, flush=True)
        manifest.write_text(json.dumps({'status':'verifying', 'files':files}, indent=2)+'\n')
    manifest.write_text(json.dumps({'status':'complete', 'files':files}, indent=2)+'\n')


if __name__ == '__main__':
    main()
