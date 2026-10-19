#!/usr/bin/env python3
"""Download the public Sound of Traffic location recordings.

The DCASE/Zenodo record also contains engine and simulated-counting assets.  This
script intentionally downloads only ``loc1``--``loc6`` from the development
record, which are the multichannel field recordings suitable for a noise pool.
The split ZIP members are kept unchanged so that the download can be resumed and
verified before extraction.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import subprocess
import sys
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen


DEFAULT_ROOT = pathlib.Path(
    "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/Sound_of_Traffic"
)
RECORDS = {
    "development": "10700792",
    "evaluation": "11209838",
}


def transfer_url(url: str) -> str:
    """Use the HTTP entrypoint for the local proxy's official-source path.

    The proxy reliably follows this endpoint to Zenodo's HTTPS/object-storage
    response, while direct HTTPS CONNECTs intermittently terminate early.  The
    archive's source MD5 is still checked after every transfer.
    """
    parsed = urlsplit(url)
    if parsed.hostname == "zenodo.org" and parsed.scheme == "https":
        return urlunsplit(("http", parsed.netloc, parsed.path, parsed.query, parsed.fragment))
    return url


def record(record_id: str) -> dict:
    with urlopen(f"https://zenodo.org/api/records/{record_id}", timeout=60) as response:
        return json.load(response)


def write_manifest(root: pathlib.Path, data: dict, record_id: str, split: str) -> list[dict]:
    files = [f for f in data["files"] if f["key"].startswith("loc")]
    manifest = {
        "record": record_id,
        "doi": data["metadata"]["doi"],
        "title": data["metadata"]["title"],
        "access_right": data["metadata"].get("access_right"),
        "source": "https://zenodo.org/records/" + record_id,
        "selection": "loc1-loc6 field recordings; engine/simulation omitted",
        "files": [
            {
                "key": f["key"],
                "size": f["size"],
                "checksum": f.get("checksum"),
                "url": f["links"]["self"],
            }
            for f in files
        ],
    }
    path = root / f"zenodo_{record_id}_{split}_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest["files"]


def verify_file(path: pathlib.Path, info: dict) -> bool:
    if not path.is_file() or path.stat().st_size != info['size']:
        return False
    algorithm, expected = info['checksum'].split(':', 1)
    digest = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest() == expected


def download(root: pathlib.Path, split: str, include_evaluation: bool, workers: int) -> int:
    split_names = ["development", "evaluation"] if include_evaluation else [split]
    env = os.environ.copy()
    # aria2 does not understand the socks5h value exported by this host.  The
    # HTTP proxy is still passed explicitly below.
    for key in ("ALL_PROXY", "all_proxy"):
        env.pop(key, None)
    proxy = env.get("HTTPS_PROXY") or env.get("https_proxy")
    for selected in split_names:
        record_id = RECORDS[selected]
        manifest_path = root / f'zenodo_{record_id}_{selected}_manifest.json'
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text())
            if saved['record'] != record_id:
                raise ValueError(f'wrong record: {manifest_path}')
            files = saved['files']
        else:
            files = write_manifest(root, record(record_id), record_id, selected)
        for info in files:
            if pathlib.Path(info['key']).name != info['key'] or not info.get('checksum'):
                raise ValueError(f'invalid source file: {info}')
        out = root / f"zenodo_{record_id}_raw"
        out.mkdir(parents=True, exist_ok=True)
        urls = [f["url"] for f in files]
        print(
            f"{selected}: {len(urls)} files, "
            f"{sum(f['size'] for f in files) / 1e9:.3f} GB -> {out}",
            flush=True,
        )
        # Positional URLs in aria2 are mirrors of ONE file. Input-file entries
        # are distinct downloads, each with its own name and source checksum.
        entries = []
        for info in files:
            checksum = info['checksum'].replace(':', '=', 1)
            entries.append(f"{transfer_url(info['url'])}\n  out={info['key']}\n  checksum={checksum}\n")
        cmd = [
            'aria2c', '--input-file=-', '--continue=true',
            '--auto-file-renaming=false', '--file-allocation=none',
            '--check-integrity=true', '--allow-overwrite=false',
            '--max-connection-per-server=4', '--split=4',
            f'--max-concurrent-downloads={workers}', '--min-split-size=32M',
            '--max-tries=10', '--retry-wait=10', '--connect-timeout=30',
            '--timeout=60', '--summary-interval=60', '--enable-color=false',
            '--show-console-readout=false', '--dir', str(out),
        ]
        if proxy:
            cmd += ['--http-proxy=' + proxy, '--https-proxy=' + proxy]
        process = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, text=True)
        try:
            process.communicate(''.join(entries))
        except BaseException:
            process.terminate()
            process.wait(timeout=30)
            raise
        if process.returncode:
            print(f'aria2 failed with exit code {process.returncode}', flush=True)
            return process.returncode
        for file_info in files:
            path = out / file_info["key"]
            if not verify_file(path, file_info):
                print(f"checksum/size mismatch: {path}", file=sys.stderr, flush=True)
                return 1
        receipt = root / f'zenodo_{record_id}_verified.json'
        receipt.write_text(json.dumps({'record': record_id, 'files': files,
                                      'verified': True}, indent=2) + '\n')
        print(f'DOWNLOAD_VERIFIED {receipt}', flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=pathlib.Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", choices=tuple(RECORDS), default="development")
    parser.add_argument(
        "--include-evaluation",
        action="store_true",
        help="also download loc1-loc6 from the public evaluation record",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / '.download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return download(args.root, args.split, args.include_evaluation, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
