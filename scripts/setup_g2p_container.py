#!/usr/bin/env python3
"""Install pinned Jammy/arm64 eSpeak packages into a shared, unprivileged prefix.

Run inside the Ascend training container. Does not alter system Python/CANN.
Melo Python dependencies and offline dictionaries are prepared separately.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import shlex
import subprocess
import urllib.request

PACKAGES = {
    'pool/universe/e/espeak-ng/espeak-ng_1.50+dfsg-10ubuntu0.1_arm64.deb':
        '1d0028a884cd27087b29360144c37a5c3e078368516e6447806e6a466250ace8',
    'pool/main/e/espeak-ng/espeak-ng-data_1.50+dfsg-10ubuntu0.1_arm64.deb':
        '394785e1c1c912488a9f4fe0111684848616b026edc27eaace1f467d1afd6637',
    'pool/main/e/espeak-ng/libespeak-ng1_1.50+dfsg-10ubuntu0.1_arm64.deb':
        '8053445a40888e1c67c2eca26f19cd62fe56db430cd5307a0dd1d897cd216f78',
    'pool/main/p/pcaudiolib/libpcaudio0_1.1-6build2_arm64.deb':
        'f437af502bba60f0730466cd3bb04c0ca7719b7b69d19fdd16a418cfe6bb31e9',
    'pool/main/s/sonic/libsonic0_0.2.0-11build1_arm64.deb':
        '0b288a852cdb98a9f41a9358065af4205d12550f3563ef17fe8c939772b0c7f0',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-root', type=Path, required=True)
    parser.add_argument('--mirror', default='https://mirrors.aliyun.com/ubuntu-ports')
    args = parser.parse_args()
    if platform.machine() not in ('aarch64', 'arm64'):
        raise RuntimeError('These pinned packages require aarch64')
    runtime = args.asset_root.resolve()/'container_runtime'
    archive = runtime/'debs'
    archive.mkdir(parents=True, exist_ok=True)

    def fetch(item):
        relative, digest = item
        path = archive/Path(relative).name
        if path.exists():
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(args.mirror.rstrip('/')+'/'+relative, timeout=45) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Package checksum mismatch: {path.name}')
        path.write_bytes(data)
        return path

    with ThreadPoolExecutor(max_workers=5) as executor:
        packages = list(executor.map(fetch, PACKAGES.items()))
    prefix = runtime/'sysroot'
    prefix.mkdir(exist_ok=True)
    for package in packages:
        subprocess.run(['dpkg-deb', '--extract', str(package), str(prefix)], check=True)
    library = prefix/'usr/lib/aarch64-linux-gnu'
    binary = prefix/'usr/bin/espeak-ng'
    shim = runtime/'bin/espeak-ng'
    shim.parent.mkdir(exist_ok=True)
    # eSpeak 1.50 silently falls back to /usr/lib for long dictionary paths.
    # Every container creates its own short alias; package bytes stay shared.
    suffix = hashlib.sha256(str(library).encode()).hexdigest()[:12]
    quoted_library = shlex.quote(str(library))
    shim.write_text('#!/bin/sh\nset -eu\nG2P_ESPEAK_LINK="/tmp/g2p-espeak-$(id -u)-'+suffix+'"\n'
        'if [ ! -L "$G2P_ESPEAK_LINK" ]; then\n'
        '  ln -s '+quoted_library+' "$G2P_ESPEAK_LINK" 2>/dev/null || test -L "$G2P_ESPEAK_LINK"\nfi\n'
        'test "$(readlink "$G2P_ESPEAK_LINK")" = '+quoted_library+'\n'
        'export LD_LIBRARY_PATH='+quoted_library+'${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n'
        'export ESPEAK_DATA_PATH="$G2P_ESPEAK_LINK/espeak-ng-data"\n'
        'exec '+shlex.quote(str(binary))+' --path="$G2P_ESPEAK_LINK" "$@"\n')
    shim.chmod(0o755)
    version = subprocess.check_output([str(shim), '--version'], text=True).strip()
    expected = json.loads((args.asset_root/'sources.json').read_text())['espeak_version'].split('  Data at:')[0]
    if version.split('  Data at:')[0] != expected:
        raise ValueError('Container eSpeak version differs from the audited frontend')
    pronunciation = subprocess.run([str(shim), '-q', '--ipa=1', '-v', 'de', '--stdin'],
        input='Das ist ein Test.\n', text=True, capture_output=True, check=True)
    if not pronunciation.stdout.strip() or pronunciation.stderr.strip():
        raise RuntimeError(f'Container eSpeak cannot load its dictionaries: {pronunciation.stderr}')
    files = {str(p.relative_to(prefix)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in prefix.rglob('*') if p.is_file() and not p.is_symlink()}
    record = dict(version=version, packages=PACKAGES, files=files, shim=str(shim))
    (runtime/'manifest.json').write_text(json.dumps(record, indent=2)+'\n')
    print('G2P_CONTAINER_READY', version, flush=True)


if __name__ == '__main__':
    main()
