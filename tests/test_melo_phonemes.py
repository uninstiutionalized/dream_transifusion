"""Real-language parity with pinned upstream; never equate coverage with accuracy."""
import importlib
import os
from pathlib import Path
import unicodedata

import pytest

from enhance_cfm.melo_phonemes import (
    MeloPhonemeFrontend, PhonemeError, load_vocabulary, validate_record,
)


@pytest.fixture(scope='module')
def frontend():
    return MeloPhonemeFrontend(os.environ.get('MELO_PHONEME_ROOT'))


@pytest.mark.parametrize('language,text', [
    ('zh', '我们用 clean speech 训练模型。'),
    ('en', 'Dr. Smith paid $12.50 at 10:30 a.m.'),
    ('ja', '今日は良い天気です。'),
    ('ko', '국물 같이 먹어요.'),
    ('fr', "Aujourd'hui, il fait beau."),
    ('es', 'Hoy hace buen tiempo.'),
])
def test_exact_upstream_phones_tones_and_language_ids(frontend, language, text):
    actual = frontend(text, language)
    module = frontend.module(language)
    normalized = module.text_normalize(unicodedata.normalize('NFKC', text))
    phones, tones, word2ph = module.g2p(normalized)
    ids, tone_ids, lang_ids = frontend.upstream.cleaned_text_to_sequence(
        phones, tones, actual['melo_language'])
    assert actual['normalized_text'] == normalized
    assert actual['phones'] == phones and actual['word2ph'] == word2ph
    assert (actual['phone_ids'], actual['tone_ids'], actual['language_ids']) == (ids, tone_ids, lang_ids)
    validate_record(actual, frontend.vocab)


def test_mandarin_english_tones_do_not_collide(frontend):
    result = frontend('妈妈和 clean speech。', 'zh')
    assert 1 in result['tone_ids']  # Mandarin first tone.
    assert any(t >= 7 for t in result['tone_ids'])  # Melo English tone offset.
    assert set(result['language_ids']) == {3}  # Official ZH_MIX_EN language ID.
    assert 'UNK' not in result['phones']


def test_german_extension_keeps_last_phone(frontend):
    result = frontend('schön', 'de')
    assert result['phones'][-2] == 'n'
    assert set(result['language_ids']) == {7}
    assert set(result['tone_ids']) == {14}
    validate_record(result, frontend.vocab)
    result = frontend('Natürlich nicht.', 'de')
    assert 'ç' in result['phones']
    assert '\u0327' not in result['phones']


def test_unsupported_script_and_silence_fail_closed(frontend):
    with pytest.raises(PhonemeError, match='Unsupported script'):
        frontend('hello Привет', 'en')
    with pytest.raises(PhonemeError, match='no spoken content'):
        frontend('...', 'en')
    with pytest.raises(PhonemeError, match='Unsupported language'):
        frontend('hello', 'xx')


def test_cache_ids_and_vocabulary_are_bound(frontend):
    result = frontend('hello', 'en')
    changed = dict(result, vocabulary_sha256='wrong')
    with pytest.raises(ValueError, match='different frontend/vocabulary'):
        validate_record(changed, frontend.vocab)
    changed = dict(result, tone_ids=[999] * result['phoneme_length'])
    with pytest.raises(ValueError, match='tone_ids'):
        validate_record(changed, frontend.vocab)
