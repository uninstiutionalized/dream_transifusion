"""Pinned MeloTTS pronunciation frontends, with a German eSpeak extension.

CPU preprocessing only. Returns fixed phone/tone/language IDs, not acoustic
tokens or frame-aligned features. Original MeloTTS sources remain unmodified.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata

from .phonemes import PhonemeError, canonical_language, eligible_utterance

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOCAB = ROOT/'configs/phonemes/melo_symbols.json'
REVISION = '209145371cff8fc3bd60d7be902ea69cbdb7965a'
LANGUAGE_CODES = {'zh': 'ZH_MIX_EN', 'en': 'EN', 'ja': 'JP', 'ko': 'KR',
                  'fr': 'FR', 'es': 'ES', 'de': 'DE'}
MODULES = {'zh': 'chinese_mix', 'en': 'english', 'ja': 'japanese',
           'ko': 'korean', 'fr': 'french', 'es': 'spanish'}


def load_vocabulary(path=DEFAULT_VOCAB):
    data = Path(path).read_bytes()
    vocab = json.loads(data)
    if len(vocab['symbols']) != len(set(vocab['symbols'])):
        raise ValueError('Duplicate phoneme symbols')
    vocab['sha256'] = hashlib.sha256(data).hexdigest()
    return vocab


def _check_script(text, language):
    """Reject scripts that a selected frontend would silently delete."""
    for char in text:
        if not unicodedata.category(char).startswith('L'):
            continue
        name = unicodedata.name(char, '')
        allowed = 'LATIN' in name
        allowed |= language in ('zh', 'ja') and ('CJK' in name or char in '々〆')
        allowed |= language == 'ja' and any(s in name for s in ('HIRAGANA', 'KATAKANA'))
        allowed |= language == 'ko' and 'HANGUL' in name
        if not allowed:
            raise PhonemeError(f'Unsupported script for {language}: {char!r} ({name})')


class MeloPhonemeFrontend:
    version = 'melotts_phones_v1'

    def __init__(self, asset_root=None, vocab_path=DEFAULT_VOCAB, espeak_binary='espeak-ng'):
        self.asset_root = Path(asset_root or os.environ.get(
            'MELO_PHONEME_ROOT', ROOT/'runs/melotts_phonemes_20261203')).resolve()
        self.vocab = load_vocabulary(vocab_path)
        self.symbol_to_id = {phone: i for i, phone in enumerate(self.vocab['symbols'])}
        manifest = self.asset_root/'sources.json'
        if not manifest.is_file():
            raise RuntimeError('Run scripts/setup_melo_phonemes.py before preprocessing')
        self.source_sha256 = hashlib.sha256(manifest.read_bytes()+Path(__file__).read_bytes()).hexdigest()
        provenance = json.loads(manifest.read_text())
        if provenance['revision'] != REVISION or self.vocab['upstream_revision'] != REVISION:
            raise ValueError('MeloTTS source/vocabulary revision mismatch')
        upstream = self.asset_root/'upstream'
        for relative, expected in provenance['files'].items():
            if hashlib.sha256((upstream/relative).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Modified upstream source: {relative}')
        for repo, info in provenance['tokenizers'].items():
            base = self.asset_root/'hf_hub'/('models--'+repo.replace('/', '--'))/'snapshots'/info['revision']
            for name, expected in info['files'].items():
                if hashlib.sha256((base/name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f'Modified tokenizer resource: {repo}/{name}')
        for name, expected in provenance.get('packages', {}).items():
            if importlib.metadata.version(name) != expected:
                raise ValueError(f'Wrong G2P dependency version: {name}; use the isolated dependencies')
        # The upstream modules use AutoTokenizer for word-to-phone bookkeeping.
        # These are local dictionaries only, with no model weight downloads.
        cache = str(self.asset_root/'hf_hub')
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                          HUGGINGFACE_HUB_CACHE=cache, HF_HUB_CACHE=cache,
                          TRANSFORMERS_CACHE=cache,
                          NLTK_DATA=str(self.asset_root/'nltk_data'),
                          TOKENIZERS_PARALLELISM='false')
        if 'melo.text' in sys.modules:
            loaded = Path(sys.modules['melo.text'].__file__).resolve()
            if not loaded.is_relative_to(upstream):
                raise RuntimeError('A different MeloTTS source is already imported')
        sys.path.insert(0, str(upstream))
        self.upstream = importlib.import_module('melo.text')
        if self.vocab['symbols'][:len(self.upstream.symbols)] != self.upstream.symbols:
            raise ValueError('Original MeloTTS symbol IDs must remain unchanged')
        import jieba
        jieba.dt.cache_file = str(self.asset_root/'jieba.cache')
        self.espeak_binary = espeak_binary

    @lru_cache(maxsize=7)
    def module(self, language):
        return importlib.import_module('melo.text.' + MODULES[language])

    def _german(self, text):
        binary = shutil.which(self.espeak_binary)
        if not binary:
            raise RuntimeError('German frontend requires espeak-ng')
        # eSpeak handles German number/abbreviation pronunciation. LF matters:
        # this host's eSpeak 1.50 loses the last character without it.
        proc = subprocess.run([binary, '-q', '--ipa=1', '-v', 'de', '--stdin'],
                              input=text+'\n', text=True, capture_output=True,
                              timeout=15, check=True)
        if proc.stderr.strip():
            raise PhonemeError('eSpeak warning: ' + proc.stderr.strip())
        switches = re.findall(r'\(([a-zA-Z-]+)\)', proc.stdout)
        value = re.sub(r'\([a-zA-Z-]+\)', '', proc.stdout)
        # Match MeloTTS FR/ES representation: individual IPA codepoints;
        # accents/stress marks are explicit symbols. No learned duration here.
        # Preserve precomposed IPA letters such as ç, as Melo FR/ES do;
        # Unicode NFD would turn ç into the wrong inventory units c + cedilla.
        phones = [c for c in value if not c.isspace() and c != '_']
        return ['_'] + phones + ['_'], [0] * (len(phones)+2), switches

    def __call__(self, text, language):
        language = canonical_language(language)
        if not str(text or '').strip():
            raise PhonemeError('Empty transcript')
        # Unicode canonicalization only; language normalizers remain upstream.
        original = str(text)
        text = unicodedata.normalize('NFKC', original).replace('’', "'")
        _check_script(text, language)
        code = LANGUAGE_CODES[language]
        switches = []
        if language == 'de':
            normalized = text
            phones, local_tones, switches = self._german(normalized)
            word2ph = None
        else:
            module = self.module(language)
            normalized = module.text_normalize(text)
            # Upstream JA/KR replace tokenizer [UNK] with silence. Reject it
            # before G2P rather than silently training on a missing word.
            texts = re.findall(r'[a-zA-Z\s]+', normalized) if language == 'zh' else [normalized]
            for value in texts:
                if module.tokenizer.unk_token in module.tokenizer.tokenize(value):
                    raise PhonemeError(f'Tokenizer UNK for {language}: {value!r}')
            phones, local_tones, word2ph = module.g2p(normalized)
        if 'UNK' in phones:
            raise PhonemeError(f'MeloTTS returned UNK for {language}: {original!r}')
        ignored = set(self.upstream.punctuation + ['_', 'SP'])
        if not any(p not in ignored for p in phones):
            raise PhonemeError('Transcript has no spoken content')
        if len(phones) != len(local_tones):
            raise PhonemeError('Phone and tone lengths differ')
        unknown = sorted(set(phones) - self.symbol_to_id.keys())
        if unknown:
            raise PhonemeError(f'Phones absent from fixed vocabulary: {unknown!r}')
        phone_ids = [self.symbol_to_id[p] for p in phones]
        offset = self.vocab['language_tone_start_map'][code]
        tone_ids = [int(t)+offset for t in local_tones]
        language_ids = [self.vocab['language_id_map'][code]] * len(phones)
        if any(t < 0 or t >= self.vocab['num_tones'] for t in tone_ids):
            raise PhonemeError(f'Tone IDs outside fixed vocabulary: {tone_ids}')
        return dict(frontend=self.version, upstream_revision=REVISION,
                    source_sha256=self.source_sha256, vocabulary_sha256=self.vocab['sha256'],
                    language=language, melo_language=code, text=original,
                    normalized_text=normalized, phones=phones, local_tones=list(local_tones),
                    phone_ids=phone_ids, tone_ids=tone_ids, language_ids=language_ids,
                    phoneme_length=len(phones), word2ph=word2ph,
                    espeak_language_switches=switches,
                    alignment='ordered_sequence_without_timestamps', bert_features=False)


def validate_record(record, vocabulary):
    """Call before collation so invalid cached IDs never reach an accelerator."""
    if record['frontend'] != vocabulary['version'] or record['vocabulary_sha256'] != vocabulary['sha256']:
        raise ValueError('Cached phonemes use a different frontend/vocabulary')
    length = record['phoneme_length']
    if not isinstance(length, int) or length <= 0:
        raise ValueError('Invalid phoneme length')
    for key, size in [('phone_ids', len(vocabulary['symbols'])),
                      ('tone_ids', vocabulary['num_tones']),
                      ('language_ids', vocabulary['num_languages'])]:
        values = record[key]
        if len(values) != length or any(not isinstance(x, int) or not 0 <= x < size for x in values):
            raise ValueError(f'Invalid {key}')
