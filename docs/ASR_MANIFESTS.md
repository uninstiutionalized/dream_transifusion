# ASR manifest preparation

`scripts/build_asr_manifest.py` converts corpus-specific transcript layouts to
one line-delimited JSON manifest. It does not copy, resample, crop, degrade, or
tokenize audio.

Each retained row has this shape:

```json
{
  "path": "/absolute/path/to/utterance.flac",
  "relative_path": "train/audio/100/200/100_200_0001.flac",
  "duration": 4.21,
  "text_plain": "they're leaving tomorrow",
  "text_written": "They're leaving tomorrow.",
  "raw_text": "They're leaving tomorrow.",
  "available_styles": ["plain", "written"],
  "language": "en",
  "source": "libritts_r",
  "split": "train-clean-100",
  "utterance_id": "100_200_0001",
  "normalizer": "asr_dual_style_v1"
}
```

`text_plain` is always present. It is lowercase and punctuation-free (with
word-internal apostrophes retained). `text_written` is only emitted when the
upstream corpus provides natural casing/punctuation; nothing attempts to add
missing written form to MLS-, AISHELL-3-, or GigaSpeech-style transcripts.

The default duration range is 0.1–10 seconds. A sibling `*.stats.json` reports
kept rows, missing/broken audio, empty text, and duration filtering.

## Examples

MLS German train:

```bash
python scripts/build_asr_manifest.py \
  --dataset mls \
  --root /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_german \
  --language de \
  --source mls_german \
  --out configs/asr_manifests/mls_german_train_le10s.jsonl \
  --workers 16
```

LibriTTS-R train defaults (`train-clean-100`, `train-clean-360`, and
`train-other-500`):

```bash
python scripts/build_asr_manifest.py \
  --dataset libritts_r \
  --root /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/LibriTTS-R \
  --language en \
  --source libritts_r \
  --out configs/asr_manifests/libritts_r_train_le10s.jsonl \
  --workers 16
```

AISHELL-3 (`--root` is its `train` directory):

```bash
python scripts/build_asr_manifest.py \
  --dataset aishell3 \
  --root /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/AISHELL-3/train \
  --language zh \
  --source aishell3 \
  --out configs/asr_manifests/aishell3_train_le10s.jsonl \
  --workers 16
```

GigaSpeech XS (`--root` is its `data` directory):

```bash
python scripts/build_asr_manifest.py \
  --dataset gigaspeech \
  --root /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/gigaspeech/data \
  --language en \
  --source gigaspeech_xs \
  --split xs \
  --out configs/asr_manifests/gigaspeech_xs_le10s.jsonl \
  --workers 16
```

GigaSpeech `<COMMA>`, `<PERIOD>`, `<QUESTIONMARK>`, and
`<EXCLAMATIONPOINT>` tokens are cleaned before normalization. Other
angle-bracket event tags such as silence/noise/music are removed. Because its
transcripts are all-caps rather than naturally cased, the manifest exposes only
the lowercase, punctuation-free `text_plain` style.

Common Voice 15 English train:

```bash
python scripts/build_asr_manifest.py \
  --dataset common_voice \
  --root /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/common_voice_15_0 \
  --language en \
  --source common_voice_15_en \
  --split train \
  --out configs/asr_manifests/common_voice_15_en_train_le10s.jsonl \
  --workers 16
```

The reader uses `transcript/<language>/<split>.tsv` (`path` and `sentence`
columns) and the local `audio/<language>/<split>/` tree. It also falls back to
the official Common Voice `clips/` layout. Natural casing and punctuation are
retained in `text_written`.

VCTK and other corpora without a repository-defined train split accept an
utterance-id allowlist:

```bash
python scripts/build_asr_manifest.py \
  --dataset vctk \
  --root /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/VCTK-Corpus \
  --language en \
  --split train \
  --split-file configs/asr_splits/vctk_train.txt \
  --out configs/asr_manifests/vctk_train_le10s.jsonl
```

Supported readers are `mls`, `libritts_r`, `vctk`, `esd`, `aishell3`,
`expresso`, `gigaspeech`, and `common_voice`. ESD accepts `--language auto`,
mapping speakers 0001–0010 to Chinese and 0011–0020 to English.

## Runtime dataset

`ASRManifestSource` reads the generated JSONL without loading every transcript
into memory. At initialization it scans rows once and stores byte offsets for
only the configured duration range. The default runtime maximum is 15 seconds,
so a reusable manifest containing utterances up to 30 seconds does not need to
be regenerated.

```python
from online_degrade_pairs import ASRManifestSource, ASRPromptSampler

source = ASRManifestSource(
    name="mls_german",
    manifest="configs/asr_manifests/mls_german_train_le30s.jsonl",
    weight=1.0,
    sample_rate=24000,
    max_seconds=15.0,
    bucket_boundaries_sec=[3, 6, 10, 15],
    written_probability=0.5,
    degradation_mode="shared",
    prompt_sampler=ASRPromptSampler(),
)
```

Audio is loaded as a complete utterance and is never cropped or padded by this
dataset. Actual decoded duration is checked against `max_seconds`. Plain versus
written style is selected only when the corresponding manifest fields exist,
and the sampled prompt explicitly describes that format.

`degradation_mode` is propagated through sample metadata for the later mixed
task collator. Use `none` for naturally noisy sources such as GigaSpeech and
`shared` for clean sources that should use the SE degrader. The runtime dataset
does not itself apply degradation.

Audit filtering, buckets, audio duration, prompt, and transcript examples with:

```bash
python scripts/audit_asr_dataset.py \
  --manifest configs/asr_manifests/mls_german_train_le30s.jsonl \
  --name mls_german \
  --max-seconds 15 \
  --bucket-boundaries-sec 3 6 10 15 \
  --degradation-mode shared \
  --samples-per-bucket 2
```
