"""Pronunciation regressions for errors found in the multilingual probe."""
import unicodedata

import pytest

from enhance_cfm.phonemes import MultilingualG2P, PhonemeError, eligible_utterance


@pytest.fixture(scope='module')
def frontend():
    return MultilingualG2P()


def phones(frontend, text, language):
    return [x for x in frontend(text, language)['tokens'] if not x.startswith('<')]


def test_mandarin_polyphones_and_tones(frontend):
    assert phones(frontend, '银行行长', 'zh') == [
        'zh:f:in', 'zh:t:2', 'zh:i:h', 'zh:f:ang', 'zh:t:2',
        'zh:i:h', 'zh:f:ang', 'zh:t:2', 'zh:i:zh', 'zh:f:ang', 'zh:t:3']
    assert phones(frontend, '重庆', 'zh')[:3] == ['zh:i:ch', 'zh:f:ong', 'zh:t:2']
    assert phones(frontend, '你好', 'zh') != phones(frontend, '你号', 'zh')
    assert 'zh:f:v' in phones(frontend, '女人和法律', 'zh')
    assert phones(frontend, '嗯', 'zh') == ['zh:f:n', 'zh:t:2']


def test_japanese_kanji_are_pronounced_not_character_names(frontend):
    assert phones(frontend, '今日は良い天気です。', 'ja') == [
        'ja:' + p for p in 'ky o o w a y o i t e N k i d e s U'.split()]


def test_korean_nasalization_and_palatalization(frontend):
    assert phones(frontend, '국물', 'ko') == ['ko:' + x for x in unicodedata.normalize('NFD', '궁물')]
    assert phones(frontend, '같이', 'ko') == ['ko:' + x for x in unicodedata.normalize('NFD', '가치')]


def test_english_stress_and_initialisms(frontend):
    assert phones(frontend, 'CFM', 'en') == ['en:' + x for x in 'S IY1 EH1 F EH1 M'.split()]
    assert 'en:IH1' in phones(frontend, 'quick', 'en')


def test_espeak_keeps_final_character_and_french_apostrophe(frontend):
    assert phones(frontend, 'schön', 'de')[-1] == 'de:n'
    assert phones(frontend, "aujourd'hui", 'fr') == ['fr:' + p for p in 'o ʒ u ʁ d y ˈi'.split()]
    assert phones(frontend, 'tiempo', 'es')[-1] == 'es:o'


def test_code_switching_and_fail_closed(frontend):
    result = frontend('我们用 clean speech 训练 CFM。', 'zh')
    assert [r['language'] for r in result['spans']] == ['zh', 'en', 'zh', 'en']
    result = frontend("I'm writing a to-do list. Ich schreibe gerade eine to-do-Liste.", 'de')
    assert result['spans'][0]['language'] == 'en'
    assert result['spans'][-1]['language'] == 'de'
    borrowed = phones(frontend, 'avec en plus cette letterbox', 'fr')
    assert any(x.startswith('en-ipa:') for x in borrowed)
    with pytest.raises(PhonemeError, match='Unsupported character'):
        frontend('hello Привет', 'en')
    with pytest.raises(PhonemeError, match='Unsupported language'):
        frontend('hello', 'xx')
    with pytest.raises(PhonemeError, match='no spoken content'):
        frontend('...', 'en')


def test_whole_utterance_duration_gate():
    assert eligible_utterance(10., 'hello')
    assert not eligible_utterance(10.001, 'hello')
    assert not eligible_utterance(.49, 'hello')
    assert not eligible_utterance(float('nan'), 'hello')
    assert not eligible_utterance(2., '')
