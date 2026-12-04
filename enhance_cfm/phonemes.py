"""CPU multilingual pronunciation frontend for the whole-utterance CFM probe.

Phone symbols are namespaced by language. They are NOT acoustic tokens, IPA
is not assumed for every backend, and no waveform or ASR model is used here.
Runtime never installs dependencies or silently substitutes another language.
"""
from __future__ import annotations

from functools import lru_cache
import importlib.util
import math
import re
import shutil
import subprocess
import unicodedata


LANGUAGES = {'en', 'zh', 'de', 'fr', 'ja', 'ko', 'es'}
ALIASES = {'eng': 'en', 'zho': 'zh', 'cmn': 'zh', 'zh-cn': 'zh',
           'deu': 'de', 'ger': 'de', 'fra': 'fr', 'fre': 'fr',
           'jpn': 'ja', 'kor': 'ko', 'spa': 'es'}
LATIN_LANGUAGES = {'en', 'de', 'fr', 'es'}
PAUSE = '<pause>'
WORD = '<word>'


class PhonemeError(ValueError):
    pass


def canonical_language(language):
    language = str(language).lower().replace('_', '-')
    language = ALIASES.get(language, language)
    if language not in LANGUAGES:
        raise PhonemeError(f'Unsupported language: {language}')
    return language


def eligible_utterance(duration, text):
    """The new probe excludes >10 s originals; it must never crop their text."""
    duration = float(duration)
    return math.isfinite(duration) and .5 <= duration <= 10.0 and bool(str(text or '').strip())


def _script_language(char, language):
    name = unicodedata.name(char, '')
    if 'CJK' in name or char in '々〆':
        if language not in ('zh', 'ja'):
            raise PhonemeError(f'Ambiguous Han character in {language}: {char!r}')
        return language
    if 'HIRAGANA' in name or 'KATAKANA' in name or char == 'ー':
        return 'ja'
    if 'HANGUL' in name:
        return 'ko'
    if 'LATIN' in name:
        return language if language in LATIN_LANGUAGES else 'en'
    if char.isdecimal():
        return language
    raise PhonemeError(f'Unsupported character {char!r} ({name})')


def split_language_spans(text, language):
    """Keep sentence context within each script; route embedded Latin to EN.

    Latin-only code switching is handled separately by the language detector
    and eSpeak language flags; script boundaries alone cannot identify it.
    """
    language = canonical_language(language)
    text = unicodedata.normalize('NFKC', str(text)).translate(str.maketrans({
        '’': "'", '‘': "'", '“': '"', '”': '"', '–': '-', '—': '-',
    }))
    spans, current, chars = [], None, []

    def flush():
        nonlocal current, chars
        value = ''.join(chars).strip()
        if value:
            spans.append((current, value))
        current, chars = None, []

    for i, char in enumerate(text):
        if char.isspace():
            if chars:
                chars.append(' ')
            continue
        # Preserve contractions and decimal punctuation for backend normalizers.
        if char in "'-" and 0 < i < len(text)-1 and text[i-1].isalpha() and text[i+1].isalpha():
            chars.append(char)
            continue
        if char in '.,' and 0 < i < len(text)-1 and text[i-1].isdecimal() and text[i+1].isdecimal():
            chars.append(char)
            continue
        if unicodedata.category(char).startswith('P'):
            flush()
            if not spans or spans[-1][0] is not None:
                spans.append((None, PAUSE))
            continue
        # Combining marks belong to the preceding Latin letter.
        if unicodedata.category(char).startswith('M') and current in LATIN_LANGUAGES:
            chars.append(char)
            continue
        selected = _script_language(char, language)
        if current != selected:
            flush()
            current = selected
        chars.append(char)
    flush()
    return text, spans


def _nltk_ready(english=False):
    import nltk
    resources = ['corpora/cmudict.zip']
    if english:
        resources += ['taggers/averaged_perceptron_tagger.zip',
                      'taggers/averaged_perceptron_tagger_eng/']
    for resource in resources:
        try:
            nltk.data.find(resource)
        except LookupError as exc:
            raise RuntimeError(f'Missing {resource}; run the phoneme frontend setup first') from exc


class MultilingualG2P:
    version = 'multilingual_phones_v1'

    def __init__(self, espeak_binary='espeak-ng'):
        self.espeak_binary = espeak_binary
        self.backends = {}
        self.detectors = {}

    def _latin_spans(self, text, language):
        # Source language is not necessarily the language of every sentence.
        # Use local language models for DE/FR/ES mixed with English, retaining
        # the metadata language for isolated/ambiguous single words.
        if language not in ('de', 'fr', 'es') or len(text.split()) < 2:
            return [(language, text)]
        from lingua import Language, LanguageDetectorBuilder
        mapping = {'de': Language.GERMAN, 'fr': Language.FRENCH, 'es': Language.SPANISH}
        if language not in self.detectors:
            self.detectors[language] = LanguageDetectorBuilder.from_languages(
                mapping[language], Language.ENGLISH).build()
        result = self.detectors[language].detect_multiple_languages_of(text)
        return [('en' if part.language == Language.ENGLISH else language,
                 text[part.start_index:part.end_index].strip()) for part in result] or [(language, text)]

    def _backend(self, language):
        if language in self.backends:
            return self.backends[language]
        if language == 'en':
            _nltk_ready(english=True)
            from g2p_en import G2p
            backend = G2p()
        elif language == 'zh':
            from pypinyin.core import Pinyin
            from pypinyin.converter import UltimateConverter
            from pypinyin_dict.phrase_pinyin_data import cc_cedict
            cc_cedict.load()
            backend = Pinyin(converter=UltimateConverter(
                neutral_tone_with_five=True, tone_sandhi=True))
        elif language == 'ja':
            import pyopenjtalk
            backend = pyopenjtalk
        elif language == 'ko':
            _nltk_ready()
            if importlib.util.find_spec('mecab') is None:
                raise RuntimeError('Korean G2P requires python-mecab-ko; automatic installation disabled')
            from g2pk2 import G2p
            backend = G2p()
        else:
            backend = shutil.which(self.espeak_binary)
            if not backend:
                raise RuntimeError('DE/FR/ES G2P requires espeak-ng')
        self.backends[language] = backend
        return backend

    @lru_cache(maxsize=8192)
    def phones_for_span(self, language, text):
        backend = self._backend(language)
        if language == 'en':
            # Preserve known words/acronyms (NASA) but spell unknown initialisms
            # such as CFM; the neural OOV fallback otherwise invents a word.
            initialisms = {'AI', 'ASR', 'CFM', 'DLM', 'CPU', 'GPU', 'NPU', 'GPT'}
            text = re.sub(r'\b[A-Z]{2,8}\b', lambda m: ' '.join(m[0])
                          if m[0] in initialisms or m[0].lower() not in backend.cmu
                          else m[0], text)
            phones = backend(text)
            valid = set(backend.phonemes) - {'<pad>', '<unk>', '<s>', '</s>'}
            result = []
            for phone in phones:
                if phone == ' ':
                    result.append(WORD)
                elif phone in valid:
                    result.append('en:' + phone)
                elif phone and all(unicodedata.category(x).startswith('P') for x in phone):
                    result.append(PAUSE)
                else:
                    raise PhonemeError(f'Unexpected English phone {phone!r}')
        elif language == 'zh':
            import cn2an
            from pypinyin import Style
            from pypinyin.style._utils import get_initials, get_finals
            normalized = cn2an.transform(text, 'an2cn')
            syllables = backend.pinyin(normalized, style=Style.TONE3, errors=lambda x: [x])
            result = []
            for (syllable,) in syllables:
                if syllable.isspace():
                    continue
                match = re.fullmatch(r'([a-zvü]+)([1-5])', syllable)
                if not match:
                    raise PhonemeError(f'Unconverted Chinese syllable {syllable!r} in {text!r}')
                base, tone = match.groups()
                base = base.replace('v', 'ü')
                if base in ('m', 'n', 'ng'):
                    initial, final = '', base  # Syllabic nasal interjections, e.g. 嗯.
                else:
                    initial, final = get_initials(base, strict=True), get_finals(base, strict=True)
                if initial:
                    result.append('zh:i:' + initial)
                if not final:
                    raise PhonemeError(f'Missing Chinese final: {syllable}')
                result.extend(('zh:f:' + final.replace('ü', 'v'), 'zh:t:' + tone))
        elif language == 'ja':
            # Bundled OpenJTalk/Sudachi dictionaries; do not fetch an optional
            # ONNX disambiguation model while preparing training records.
            phones = backend.g2p(text, join=False, predict_nani=False)
            allowed = set('a i u e o A I U E O k ky g gy s sh z j t ts ch ty d dy '
                          'n ny h hy f b by p py m my y r ry w v N cl'.split())
            result = []
            for phone in phones:
                if phone in ('pau', 'sil'):
                    result.append(PAUSE)
                elif phone in allowed:
                    result.append('ja:' + phone)
                else:
                    raise PhonemeError(f'Unexpected Japanese phone {phone!r}')
        elif language == 'ko':
            pronunciation = backend(text, descriptive=False, group_vowels=False)
            result = []
            for char in unicodedata.normalize('NFD', pronunciation):
                if char.isspace():
                    result.append(WORD)
                elif 0x1100 <= ord(char) <= 0x11ff:
                    result.append('ko:' + char)
                else:
                    raise PhonemeError(f'Unconverted Korean character {char!r}')
        else:
            from num2words import num2words
            normalized = re.sub(r'\d+(?:[.,]\d+)?',
                                lambda m: num2words(m[0].replace(',', '.'), lang=language), text)
            voice = {'de': 'de', 'fr': 'fr-fr', 'es': 'es'}[language]
            proc = subprocess.run([backend, '-q', '--ipa=1', '-v', voice, '--stdin'],
                                  # eSpeak 1.50 drops the last character of an
                                  # unterminated stdin line. Always send LF.
                                  input=normalized + '\n', text=True, capture_output=True, timeout=15, check=True)
            if proc.stderr.strip():
                raise PhonemeError(f'eSpeak warning: {proc.stderr.strip()}')
            result = []
            active = language
            for match in re.finditer(r'\(([a-zA-Z-]+)\)|([^\s_()]+)|(\s+)', proc.stdout.strip()):
                switched, phone, space = match.groups()
                if switched:
                    selected = canonical_language(switched)
                    if selected not in LATIN_LANGUAGES:
                        raise PhonemeError(f'Unsupported eSpeak language switch: {switched}')
                    # eSpeak's English inventory is IPA, not ARPABET. Keep
                    # explicit provenance instead of conflating the symbols.
                    active = 'en-ipa' if selected == 'en' else selected
                elif phone:
                    phone = phone.strip('-')  # eSpeak liaison/clause marker.
                    if phone:
                        result.append(active + ':' + phone)
                elif space and result and result[-1] != WORD:
                    result.append(WORD)
        if not any(not x.startswith('<') for x in result):
            raise PhonemeError(f'No phones for {language}: {text!r}')
        return tuple(result)

    def __call__(self, text, language):
        language = canonical_language(language)
        normalized, spans = split_language_spans(text, language)
        tokens, records = [], []
        for span_language, value in spans:
            if span_language is None:
                tokens.append(PAUSE)
                continue
            for selected, text_part in self._latin_spans(value, span_language):
                phones = list(self.phones_for_span(selected, text_part))
                tokens.append('<lang:' + selected + '>')
                tokens.extend(phones)
                records.append(dict(language=selected, source_language=span_language,
                                    text=text_part, phones=phones))
        if not records:
            raise PhonemeError('Transcript has no spoken content')
        return dict(frontend=self.version, language=language, text=str(text),
                    normalized_text=normalized, tokens=tokens, spans=records)
