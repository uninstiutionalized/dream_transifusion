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

## URGENT 2026 Track 1 WER, CER, and CAcc

`evaluation.urgent2026` follows the official
[`calculate_wer.py`](https://github.com/urgent-challenge/urgent2026_challenge_track1/blob/main/evaluation_metrics/calculate_wer.py)
and `owsm_utils.py` behavior at commit
`b1dc3ad1e86419ff0bd666f455bda7936bff0e9a`. It uses
`espnet/owsm_v3.1_ebf`, the oracle ISO 639-2 language ID, beam size 5, 16 kHz
audio, and ESPnet's `TextCleaner("whisper_basic")`.

This metric has a dedicated, downgraded ESPnet environment and should be run
with:

```text
docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:espnet
```

Inputs use Kaldi-style whitespace-separated files:

```text
# enhanced.scp
utt-001 /absolute/path/to/enhanced.wav

# text
utt-001 Ground-truth transcription

# utt2lang (ISO 639-2)
utt-001 eng
```

Run OWSM once and save its hypotheses to a reusable JSONL cache:

```bash
python -m evaluation.urgent2026 transcribe \
  --enhanced-scp /data/enhanced.scp \
  --text /data/text \
  --utt2lang /data/utt2lang \
  --device cuda \
  --model-tag /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf \
  --cache /results/urgent2026_transcripts.jsonl \
  --resume
```

Scoring can then be repeated without loading OWSM or decoding audio again:

```bash
python -m evaluation.urgent2026 score \
  --cache /results/urgent2026_transcripts.jsonl \
  --output-dir /results/urgent2026
```

For a small evaluation, both stages can run together:

```bash
python -m evaluation.urgent2026 run \
  --enhanced-scp /data/enhanced.scp \
  --text /data/text \
  --utt2lang /data/utt2lang \
  --device cuda \
  --model-tag /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf \
  --cache /results/urgent2026_transcripts.jsonl \
  --output-dir /results/urgent2026
```

The scorer writes official-compatible `WER.scp`, `CER.scp`, and `RESULTS.txt`,
plus normalized reference/hypothesis SCPs, `urgent2026_per_utt.csv`, and
`urgent2026_metrics.json`. Corpus rates are computed after summing edit counts:

```text
CER = (replace + delete + insert) / (replace + delete + equal)
CAcc = 1 - CER
```

Official CER tokenization includes whitespace in the normalized text. CAcc is
not clamped, so it can be negative when insertions make CER greater than 1.
References equal to `<not-available>` are skipped before audio loading and ASR.

Audio up to 30 seconds is padded/truncated to exactly 30 seconds before normal
decoding. Longer audio uses OWSM long-form decoding with official timestamp
rendering; if that fails, evaluation falls back to standard decoding of the
first 30 seconds, matching the challenge implementation.

## URGENT 2026 Track 1 speaker similarity (SpkSim)

SpkSim is the cosine similarity between clean-reference and enhanced-speech
embeddings from ESPnet's
[`espnet/voxcelebs12_rawnet3`](https://huggingface.co/espnet/voxcelebs12_rawnet3)
model. The model weights are CC BY 4.0. Download the expanded model tree to
`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/voxcelebs12_rawnet3/`, then run it in the same dedicated
ESPnet image used for CAcc:

```bash
python -m evaluation.urgent2026_spksim \
  --ref-scp /data/reference.scp \
  --enhanced-scp /data/enhanced.scp \
  --model-tag /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/voxcelebs12_rawnet3 \
  --device cuda \
  --output-dir /results/spksim
```

Both SCP inputs use `<utt_id> <audio_path>`. The enhanced SCP determines output
order, and every enhanced ID must exist in the reference SCP. Enhanced audio is
aligned onto the clean reference in memory: converted to mono, resampled with
`soxr` to the reference sample rate, then padded or cropped to the reference
length. After that, the official path applies: pairs not already at 16 kHz are
resampled together with `soxr` before RawNet3. No aligned copies are written to
disk.

Each utterance is scored independently, and corpus SpkSim is the unweighted
arithmetic mean of per-utterance cosine similarities. The theoretical range is
`[-1, 1]`. Outputs are official-compatible `SpeakerSimilarity.scp` and
`RESULTS.txt`, plus `urgent2026_spksim.csv` and `urgent2026_spksim.json`.

## WavLM-large speaker similarity (sure-evaluation)

This is the Seed-TTS-Eval WavLM-large SIM (`sim/wavlm-large`), not the URGENT
RawNet3 SpkSim above. It runs in
`docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sure-eval:v1.0`. Prediction and
reference embeddings are extracted independently after each file is resampled
to 16 kHz, so enhanced audio does not need to match the clean sample rate or
length.

Project outputs are Kaldi SCPs (`<utt_id> <audio_path>`). Convert them and
score with:

```bash
bash evaluation/speaker_sim_wavlm.sh \
  --ref-scp /path/to/spk1.scp \
  --ref-root /path/to/urgent2026_test/track1/nonblind_with_label \
  --enhanced-scp /path/to/eval/enhanced.scp \
  --output-dir /path/to/eval \
  --gpu 7
```

`--ref-root` is required when the official `spk1.scp` uses relative clean
paths. `--enhanced-dir` can replace `--enhanced-scp` when restored files are
named `<utt_id>.wav`. The wrapper writes `wavlm_large_sim_pairs.jsonl`, runs
the sure-eval node, then writes `wavlm_large_sim.json`,
`wavlm_large_sim.csv`, `WavLMSpeakerSimilarity.scp`, and
`RESULTS_wavlm_spksim.txt`.
