#!/usr/bin/env python3
"""Prepare pinned, unmodified MeloTTS text sources and offline tokenizer assets.

Only tokenizer dictionaries/configs are downloaded; BERT and TTS weights are
not required for phones/tones/language IDs. Install into a separate CPU root.
"""
import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REVISION = '209145371cff8fc3bd60d7be902ea69cbdb7965a'
ARCHIVE_SHA256 = '3edf1b2ab60e777691ab2ec5fba837e278f60761c296bc5d753da5ab8ab5754e'
MODELS = ('bert-base-uncased', 'bert-base-multilingual-uncased',
          'tohoku-nlp/bert-base-japanese-v3', 'kykim/bert-kor-base',
          'dbmdz/bert-base-french-europeana-cased',
          'dccuchile/bert-base-spanish-wwm-uncased')
TOKENIZER_FILES = {'config.json', 'tokenizer.json', 'tokenizer_config.json',
                   'special_tokens_map.json', 'added_tokens.json', 'vocab.txt'}


def fetch(url, proxy=None):
    proxies = {'https': proxy, 'http': proxy} if proxy else {}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
    with opener.open(url, timeout=45) as response:
        return response.read()


def hf_fetch(path, proxy):
    error = None
    for endpoint, route in [('https://hf-mirror.com', None),
                            ('https://huggingface.co', proxy),
                            ('https://huggingface.co', proxy),
                            ('https://huggingface.co', proxy)]:
        try:
            return fetch(endpoint + path, route)
        except Exception as exc:
            error = exc
    raise RuntimeError(f'Could not download {path}: {error}')


def prepare_source(out, proxy):
    archive_path = out/'upstream.zip'
    url = f'https://codeload.github.com/myshell-ai/MeloTTS/zip/{REVISION}'
    data = archive_path.read_bytes() if archive_path.exists() else fetch(url, proxy)
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError('MeloTTS source checksum mismatch')
    archive_path.write_bytes(data)
    files = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.infolist():
            relative = Path(*Path(member.filename).parts[1:])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe upstream archive member')
            if member.is_dir():
                continue
            selected = str(relative) in ('LICENSE', 'requirements.txt', 'setup.py')
            selected |= (str(relative).startswith('melo/text/') and
                         relative.suffix in ('.py', '.txt', '.json', '.rep') and
                         relative.name != 'example_ipa.txt')
            if not selected:
                continue
            content = archive.read(member)
            target = out/'upstream'/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != content:
                raise ValueError(f'Upstream source was modified: {target}')
            target.write_bytes(content)
            files[str(relative)] = hashlib.sha256(content).hexdigest()
    return dict(repository='https://github.com/myshell-ai/MeloTTS', revision=REVISION,
                archive_sha256=ARCHIVE_SHA256, files=files)


def prepare_tokenizer(repo, out, proxy, lock):
    previous = lock.get(repo)
    if previous:
        revision, names = previous['revision'], list(previous['files'])
    else:
        info = json.loads(hf_fetch('/api/models/' + repo, proxy))
        revision = info['sha']
        names = [r['rfilename'] for r in info['siblings'] if r['rfilename'] in TOKENIZER_FILES]
    if 'vocab.txt' not in names:
        raise ValueError(f'Missing tokenizer vocabulary for {repo}')
    cache = out/'hf_hub'/('models--' + repo.replace('/', '--'))
    files = {}
    for name in names:
        target = cache/'snapshots'/revision/name
        target.parent.mkdir(parents=True, exist_ok=True)
        data = target.read_bytes() if target.exists() else hf_fetch(f'/{repo}/resolve/{revision}/{name}', proxy)
        digest = hashlib.sha256(data).hexdigest()
        if previous and digest != previous['files'][name]:
            raise ValueError(f'Tokenizer checksum mismatch: {repo}/{name}')
        target.write_bytes(data)
        files[name] = digest
    (cache/'refs').mkdir(exist_ok=True)
    (cache/'refs/main').write_text(revision)
    print('TOKENIZER_READY', repo, revision, flush=True)
    return repo, dict(revision=revision, files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--proxy')
    parser.add_argument('--index-url', default='https://pypi.tuna.tsinghua.edu.cn/simple')
    parser.add_argument('--skip-pip', action='store_true')
    args = parser.parse_args()
    out = args.output_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = prepare_source(out, args.proxy)
    dependencies = out/'dependencies'
    if not args.skip_pip:
        if dependencies.exists() and any(dependencies.iterdir()):
            raise FileExistsError('Choose a fresh dependency root or pass --skip-pip')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--target', str(dependencies),
                        '--ignore-installed', '--index-url', args.index_url, '-r',
                        str(ROOT/'configs/phonemes/melo_requirements.txt')], check=True)
    command = [sys.executable, str(ROOT/'scripts/setup_phoneme_frontend.py'),
               '--output-root', str(out), '--skip-pip']
    if args.proxy:
        command += ['--proxy', args.proxy]
    subprocess.run(command, check=True)
    lock_path = ROOT/'configs/phonemes/melo_tokenizers.lock.json'
    lock = json.loads(lock_path.read_text())
    if set(lock) != set(MODELS):
        raise ValueError('Repository tokenizer lock must pin every frontend resource')
    local_path = out/'tokenizers.lock.json'
    if local_path.exists() and json.loads(local_path.read_text()) != lock:
        raise ValueError('Local tokenizer lock differs from the repository lock; use a fresh asset root')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        pairs = list(pool.map(lambda repo: prepare_tokenizer(repo, out, args.proxy, lock), MODELS))
    tokenizers = dict(pairs)
    local_path.write_text(json.dumps(tokenizers, indent=2, sort_keys=True)+'\n')
    source['tokenizers'] = tokenizers
    source['packages'] = {d.metadata['Name']: d.version for d in
                          importlib.metadata.distributions(path=[str(dependencies)])}
    source['nltk_data'] = json.loads((out/'nltk_data/sources.json').read_text())
    source['espeak_version'] = subprocess.check_output(['espeak-ng', '--version'], text=True).strip()
    (out/'sources.json').write_text(json.dumps(source, indent=2, sort_keys=True)+'\n')
    print('MELO_FRONTEND_ASSETS_READY', out, flush=True)


if __name__ == '__main__':
    main()
