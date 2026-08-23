# Speech-quality evaluation

This directory contains no-reference speech-quality metrics. All commands are
run from the repository root. Inputs may be one audio file or a directory;
directories are searched recursively for WAV, FLAC, and MP3 files.

## UTMOS22

`evaluation.utmos` evaluates speech with the UTMOS22 strong learner described
by [sarulab-speech/UTMOS22](https://github.com/sarulab-speech/UTMOS22). The
official repository's quick-prediction instructions point to a separate demo,
while its training code pins PyTorch 1.11 and a custom fairseq fork. For a
small, current-runtime integration we therefore pin
[`tarepan/SpeechMOS:v1.2.0`](https://github.com/tarepan/SpeechMOS/tree/v1.2.0),
whose UTMOS22 checkpoint is converted from the official strong-learner
checkpoint and whose implementation credits the official MIT-licensed source.

The first run downloads the pinned Torch Hub source and checkpoint. Later runs
reuse the cache.

```bash
python -m evaluation.utmos \
  --testset-dir /path/to/audio \
  --device cuda \
  --cache-dir /path/to/model-cache/torch-hub \
  --csv-path /path/to/results/utmos.csv \
  --json-path /path/to/results/summary.json
```

The CSV columns are `filename` and `UTMOS`. `summary.json` receives the mean
`UTMOS` value without deleting metrics already stored in that JSON object.

## NISQA v2.0

NISQA uses the official
[`gabrielmittag/NISQA`](https://github.com/gabrielmittag/NISQA) implementation.
Clone it once at the default location:

```bash
git clone --depth 1 https://github.com/gabrielmittag/NISQA evaluation/NISQA
```

The repository includes `weights/nisqa.tar`, the correct multidimensional
model for transmitted/restored speech. Do not use `nisqa_tts.tar` here: that
model estimates synthesized-speech naturalness rather than enhancement
quality.

```bash
python -m evaluation.nisqa \
  --testset-dir /path/to/audio \
  --device cuda \
  --batch-size 10 \
  --repo-path evaluation/NISQA \
  --csv-path /path/to/results/nisqa.csv \
  --json-path /path/to/results/summary.json
```

The CSV contains overall MOS plus noisiness, discontinuity, coloration, and
loudness estimates. The corresponding mean keys are merged into the JSON:
`NISQA_MOS`, `NISQA_NOISINESS`, `NISQA_DISCONTINUITY`, `NISQA_COLORATION`, and
`NISQA_LOUDNESS`.

NISQA's **code** is MIT licensed, but its pretrained **weights** are licensed
CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike). Check that this is
compatible with the intended evaluation/distribution workflow before using or
redistributing the weights.

## Python API

```python
from evaluation import calculate_nisqa_score, calculate_utmos_score

calculate_utmos_score("audio", csv_path="utmos.csv", device="cuda")
calculate_nisqa_score("audio", csv_path="nisqa.csv", device="cuda")
```

Both functions return a `pandas.DataFrame`. Supplying the same `json_path` to
DNSMOS, UTMOS, and NISQA allows their aggregate values to coexist.
