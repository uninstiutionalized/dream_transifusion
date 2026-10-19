#!/usr/bin/env python3
"""Download all 26 official ESC-US archives, with resumable transfers and MD5."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import urlsplit, urlunsplit

import requests

from download_sound_of_traffic import verify_file


DEFAULT_ROOT = Path('/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/ESC-US')
DOI = 'doi:10.7910/DVN/YDEPUT'


def transfer_url(url: str) -> str:
    """Use Dataverse's HTTP entrypoint; the proxy follows it to signed HTTPS."""
    parsed = urlsplit(url)
    if parsed.hostname == "dataverse.harvard.edu" and parsed.scheme == "https":
        return urlunsplit(("http", parsed.netloc, parsed.path, parsed.query, parsed.fragment))
    return url


def source_manifest(root: Path) -> dict:
    path = root / 'source_manifest.json'
    if path.exists():
        result = json.loads(path.read_text())
    else:
        response = requests.get('https://dataverse.harvard.edu/api/search',
                                params={'q': '"ESC-US"', 'type': 'file', 'per_page': 100},
                                timeout=60)
        response.raise_for_status()
        items = response.json()['data']['items']
        files = []
        for item in items:
            if item.get('dataset_persistent_id') != DOI or not item['name'].startswith('ESC-US-'):
                continue
            if item.get('restricted'):
                raise RuntimeError(f'restricted source: {item["name"]}')
            checksum = item['checksum']
            files.append({'key': item['name'], 'size': item['size_in_bytes'],
                          'checksum': checksum['type'].lower() + ':' + checksum['value'],
                          'url': item['url'], 'file_id': item['file_id']})
        result = {'doi': DOI, 'source': 'https://doi.org/10.7910/DVN/YDEPUT',
                  'selection': 'all ESC-US archives, including metadata archive 00',
                  'files': sorted(files, key=lambda row: row['key'])}
    expected = {f'ESC-US-{i:02d}.tar.gz' for i in range(26)}
    if result.get('doi') != DOI or {row['key'] for row in result['files']} != expected:
        raise RuntimeError('official ESC-US inventory is incomplete or belongs to another dataset')
    if len(result['files']) != len(expected):
        raise RuntimeError('duplicate ESC-US archive entries')
    if not path.exists():
        path.write_text(json.dumps(result, indent=2) + '\n')
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / '.download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = source_manifest(args.root)
        raw = args.root / 'raw'
        raw.mkdir(exist_ok=True)
        env = os.environ.copy()
        for name in ('ALL_PROXY', 'all_proxy'):
            env.pop(name, None)
        proxy = env.get('HTTPS_PROXY') or env.get('https_proxy')
        entries = []
        for row in manifest['files']:
            entries.append(f"{transfer_url(row['url'])}\n  out={row['key']}\n  checksum={row['checksum'].replace(':', '=', 1)}\n")
        cmd = ['aria2c', '--input-file=-', '--continue=true', '--check-integrity=true',
               '--auto-file-renaming=false', '--allow-overwrite=false', '--file-allocation=none',
               '--max-connection-per-server=4', '--split=4', '--min-split-size=32M',
               f'--max-concurrent-downloads={args.workers}', '--max-tries=10', '--retry-wait=10',
               '--connect-timeout=30', '--timeout=60', '--summary-interval=60',
               '--enable-color=false', '--show-console-readout=false', '--dir', str(raw)]
        if proxy:
            cmd += ['--http-proxy=' + proxy, '--https-proxy=' + proxy]
        print(f"ESC-US: {len(entries)} archives, {sum(row['size'] for row in manifest['files'])} bytes", flush=True)
        process = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, text=True)
        try:
            process.communicate(''.join(entries))
        except BaseException:
            process.terminate()
            process.wait(timeout=30)
            raise
        if process.returncode:
            return process.returncode
        for row in manifest['files']:
            if not verify_file(raw / row['key'], row):
                raise RuntimeError(f"source checksum mismatch: {row['key']}")
        receipt = args.root / 'download_verified.json'
        receipt.write_text(json.dumps({'verified': True, **manifest}, indent=2) + '\n')
        print(f'DOWNLOAD_VERIFIED {receipt}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
