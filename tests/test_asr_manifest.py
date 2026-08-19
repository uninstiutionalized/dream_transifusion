import json
from pathlib import Path

import soundfile as sf
import torch

from online_degrade_pairs.asr_manifest import (
    build_asr_manifest,
    normalize_plain_text,
    normalize_written_text,
)


def _write_wav(path: Path, seconds: float, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = torch.zeros(int(seconds * sample_rate), dtype=torch.float32).numpy()
    # Explicit WAV lets fixtures exercise an MP3 filename without requiring an
    # MP3 encoder; libsndfile probes the file header when reading duration.
    sf.write(str(path), samples, sample_rate, format="WAV")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_dual_style_normalization_preserves_written_information():
    raw = "  They're Leaving — Tomorrow!  "
    assert normalize_written_text(raw) == "They're Leaving — Tomorrow!"
    assert normalize_plain_text(raw, "en") == "they're leaving tomorrow"
    assert normalize_plain_text("你好，世界！", "zh") == "你好世界"


def test_build_mls_manifest_filters_duration_and_emits_plain_only(tmp_path: Path):
    root = tmp_path / "mls_german"
    transcript = root / "train" / "transcripts.txt"
    transcript.parent.mkdir(parents=True)
    transcript.write_text(
        "100_200_0001\tdas ist ein test\n100_200_0002\tdas ist zu lang\n",
        encoding="utf-8",
    )
    _write_wav(root / "train" / "audio" / "100" / "200" / "100_200_0001.flac", 1.0)
    _write_wav(root / "train" / "audio" / "100" / "200" / "100_200_0002.flac", 2.5)

    out = tmp_path / "mls.jsonl"
    stats = build_asr_manifest(
        dataset="mls",
        root=root,
        out_path=out,
        language="de",
        source="mls_german",
        max_seconds=2.0,
        workers=2,
    )

    rows = _read_jsonl(out)
    assert len(rows) == 1
    assert rows[0]["text_plain"] == "das ist ein test"
    assert rows[0]["text_written"] is None
    assert rows[0]["available_styles"] == ["plain"]
    assert rows[0]["relative_path"] == "train/audio/100/200/100_200_0001.flac"
    assert stats["counts"]["kept"] == 1
    assert stats["counts"]["too_long"] == 1
    assert out.with_suffix(".stats.json").is_file()


def test_build_libritts_manifest_emits_plain_and_written(tmp_path: Path):
    root = tmp_path / "LibriTTS-R"
    audio = root / "train-clean-100" / "12" / "34" / "12_34_000001.wav"
    _write_wav(audio, 0.5, sample_rate=24000)
    audio.with_suffix(".normalized.txt").write_text(
        "Hello, World!\n",
        encoding="utf-8",
    )

    out = tmp_path / "libritts.jsonl"
    build_asr_manifest(
        dataset="libritts_r",
        root=root,
        out_path=out,
        language="en",
        splits=["train-clean-100"],
        workers=1,
    )

    row = _read_jsonl(out)[0]
    assert row["raw_text"] == "Hello, World!"
    assert row["text_written"] == "Hello, World!"
    assert row["text_plain"] == "hello world"
    assert row["available_styles"] == ["plain", "written"]


def test_build_aishell3_manifest_removes_pinyin(tmp_path: Path):
    root = tmp_path / "AISHELL-3" / "train"
    (root / "content.txt").parent.mkdir(parents=True, exist_ok=True)
    (root / "content.txt").write_text(
        "SSB0001.wav\t广 guang3 州 zhou1 你 ni3 好 hao3！\n",
        encoding="utf-8",
    )
    _write_wav(root / "wav" / "SSB0001" / "SSB0001.wav", 0.75, sample_rate=44100)

    out = tmp_path / "aishell3.jsonl"
    build_asr_manifest(
        dataset="aishell3",
        root=root,
        out_path=out,
        language="zh",
        workers=1,
    )

    row = _read_jsonl(out)[0]
    # AISHELL-3 supplies character/pinyin pairs, not independently curated
    # natural written casing/punctuation, so only the plain target is exposed.
    assert row["text_written"] is None
    assert row["text_plain"] == "广州你好"
    assert row["language"] == "zh"


def test_missing_audio_is_reported_not_written(tmp_path: Path):
    root = tmp_path / "mls"
    transcript = root / "train" / "transcripts.txt"
    transcript.parent.mkdir(parents=True)
    transcript.write_text("1_2_3\tmissing audio\n", encoding="utf-8")
    out = tmp_path / "missing.jsonl"

    stats = build_asr_manifest(
        dataset="mls",
        root=root,
        out_path=out,
        language="en",
        workers=1,
    )

    assert _read_jsonl(out) == []
    assert stats["counts"]["missing_audio"] == 1


def test_vctk_split_allowlist_and_natural_text(tmp_path: Path):
    root = tmp_path / "VCTK-Corpus"
    text_root = root / "txt" / "p225"
    text_root.mkdir(parents=True)
    (text_root / "p225_001.txt").write_text("Please call Stella.\n", encoding="utf-8")
    (text_root / "p225_002.txt").write_text("Do not include me.\n", encoding="utf-8")
    _write_wav(root / "wav48_silence_trimmed" / "p225" / "p225_001_mic1.flac", 0.5, 48000)
    _write_wav(root / "wav48_silence_trimmed" / "p225" / "p225_002_mic1.flac", 0.5, 48000)
    split_file = tmp_path / "vctk_train.txt"
    split_file.write_text("p225_001\n", encoding="utf-8")

    out = tmp_path / "vctk.jsonl"
    build_asr_manifest(
        dataset="vctk",
        root=root,
        out_path=out,
        language="en",
        splits=["train"],
        split_file=split_file,
        workers=1,
    )

    rows = _read_jsonl(out)
    assert [row["utterance_id"] for row in rows] == ["p225_001"]
    assert rows[0]["text_plain"] == "please call stella"
    assert rows[0]["text_written"] == "Please call Stella."


def test_esd_auto_language_and_expresso_markup(tmp_path: Path):
    esd_root = tmp_path / "ESD"
    speaker = esd_root / "0001"
    speaker.mkdir(parents=True)
    (speaker / "0001.txt").write_text("0001_000001\t你好，世界！\tNeutral\n", encoding="utf-8")
    _write_wav(speaker / "Neutral" / "0001_000001.wav", 0.4)
    esd_out = tmp_path / "esd.jsonl"
    build_asr_manifest(
        dataset="esd",
        root=esd_root,
        out_path=esd_out,
        language="auto",
        workers=1,
    )
    esd_row = _read_jsonl(esd_out)[0]
    assert esd_row["language"] == "zh"
    assert esd_row["text_plain"] == "你好世界"

    expresso_root = tmp_path / "expresso"
    expresso_root.mkdir()
    (expresso_root / "read_transcriptions.txt").write_text(
        "ex001\tA <breath> *quiet* sentence.\n",
        encoding="utf-8",
    )
    split_file = tmp_path / "expresso_train.txt"
    split_file.write_text("ex001\n", encoding="utf-8")
    _write_wav(expresso_root / "audio_48khz" / "read" / "speaker" / "default" / "base" / "ex001.wav", 0.6, 48000)
    expresso_out = tmp_path / "expresso.jsonl"
    build_asr_manifest(
        dataset="expresso",
        root=expresso_root,
        out_path=expresso_out,
        language="en",
        split_file=split_file,
        workers=1,
    )
    expresso_row = _read_jsonl(expresso_out)[0]
    assert expresso_row["text_written"] == "A quiet sentence."
    assert expresso_row["text_plain"] == "a quiet sentence"


def test_gigaspeech_xs_special_tokens_and_audio_path(tmp_path: Path):
    root = tmp_path / "gigaspeech" / "data"
    metadata = root / "metadata" / "xs_metadata" / "xs_chunks_0000_metadata.csv"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(
        "sid,text_tn\n"
        'YOU000000001S0000000,"HELLO <COMMA> HOW ARE YOU <QUESTIONMARK> <SIL>"\n',
        encoding="utf-8",
    )
    audio = root / "audio" / "xs_files" / "xs_chunks_0000" / "YOU000000001S0000000.wav"
    _write_wav(audio, 0.8)

    out = tmp_path / "gigaspeech_xs.jsonl"
    build_asr_manifest(
        dataset="gigaspeech",
        root=root,
        out_path=out,
        language="en",
        source="gigaspeech_xs",
        workers=2,
    )

    row = _read_jsonl(out)[0]
    # GigaSpeech text_tn is all-caps. Keep its punctuation cleanup as the raw
    # basis for plain normalization, but do not claim it is natural written text.
    assert row["text_written"] is None
    assert row["text_plain"] == "hello how are you"
    assert row["available_styles"] == ["plain"]
    assert row["split"] == "xs"
    assert row["relative_path"] == "audio/xs_files/xs_chunks_0000/YOU000000001S0000000.wav"


def test_common_voice_split_tsv_and_natural_text(tmp_path: Path):
    root = tmp_path / "common_voice_15_0"
    transcript = root / "transcript" / "en" / "train.tsv"
    transcript.parent.mkdir(parents=True)
    transcript.write_text(
        "client_id\tpath\tsentence\tup_votes\tdown_votes\n"
        "speaker-a\tcommon_voice_en_1.mp3\tHow's the weather today?\t2\t0\n",
        encoding="utf-8",
    )
    audio = root / "audio" / "en" / "train" / "common_voice_en_1.mp3"
    _write_wav(audio, 0.7, sample_rate=48000)

    out = tmp_path / "common_voice_en_train.jsonl"
    build_asr_manifest(
        dataset="common_voice",
        root=root,
        out_path=out,
        language="en",
        source="common_voice_15_en",
        workers=2,
    )

    row = _read_jsonl(out)[0]
    assert row["text_written"] == "How's the weather today?"
    assert row["text_plain"] == "how's the weather today"
    assert row["available_styles"] == ["plain", "written"]
    assert row["split"] == "train"
    assert row["relative_path"] == "audio/en/train/common_voice_en_1.mp3"
