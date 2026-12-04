#!/usr/bin/env python3
"""Install isolated CPU G2P dependencies and pinned NLTK data."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = [
    ('corpora', 'cmudict', 'd07cca47fd72ad32ea9d8ad1219f85301eeaf4568f8b6b73747506a71fb5afd6'),
    ('taggers', 'averaged_perceptron_tagger', 'e1f13cf2532daadfd6f3bc481a49859f0b8ea6432ccdcd83e6a49a5f19008de9'),
    ('taggers', 'averaged_perceptron_tagger_eng', '6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--index-url', default='https://pypi.tuna.tsinghua.edu.cn/simple')
    parser.add_argument('--proxy', help='Optional HTTP(S) proxy for official NLTK assets')
    parser.add_argument('--skip-pip', action='store_true', help='Verify assets in an already installed environment')
    args = parser.parse_args()
    if not shutil.which('espeak-ng'):
        raise RuntimeError('Install espeak-ng on the CPU preprocessing host first')
    out = args.output_root.resolve()
    dependencies = out/'dependencies'
    if not args.skip_pip:
        if dependencies.exists() and any(dependencies.iterdir()):
            raise FileExistsError(f'{dependencies} exists; choose a new root or --skip-pip')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--target', str(dependencies),
                        '--ignore-installed', '--index-url', args.index_url, '-r',
                        str(ROOT/'configs/phonemes/requirements.txt')], check=True)
    proxies = {'http':args.proxy, 'https':args.proxy} if args.proxy else {}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
    sources = []
    for kind, name, expected in ASSETS:
        target = out/'nltk_data'/kind
        target.mkdir(parents=True, exist_ok=True)
        archive_path = target/(name+'.zip')
        url = f'https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/{kind}/{name}.zip'
        if archive_path.exists():
            data = archive_path.read_bytes()
        else:
            with opener.open(url, timeout=30) as response:
                data = response.read()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError(f'NLTK checksum mismatch for {name}: {actual}')
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for member in archive.infolist():
                relative = Path(member.filename)
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Unsafe NLTK archive member')
            if not (target/name).exists():
                archive.extractall(target)
        if not archive_path.exists():
            archive_path.write_bytes(data)
        sources.append(dict(name=name, url=url, sha256=actual, bytes=len(data)))
    (out/'nltk_data/sources.json').write_text(json.dumps(sources, indent=2)+'\n')
    print(json.dumps(dict(dependencies=str(dependencies), nltk_data=str(out/'nltk_data'),
                         espeak=shutil.which('espeak-ng')), indent=2))


if __name__ == '__main__':
    main()
