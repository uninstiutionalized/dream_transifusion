---
name: nisqa-eval
description: >-
  Runs NISQA non-reference speech quality prediction (mos_pred and optional
  multidimensional scores) on wav directories via SenSE NISQA integration and
  Docker. Use when the user asks for NISQA, mos_pred, or NISQA v2 metrics on
  enhanced audio.
---

# NISQA Evaluation (SenSE)

## Prerequisites

- Docker: `docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2` (CPU OK)
- NISQA code: `src/sense/eval/NISQA/` (official gabrielmittag/NISQA + weights)
- Weights in `src/sense/eval/NISQA/weights/`:
  - `nisqa.tar` — **default**: MOS + noi/dis/col/loud (NISQA_DIM, v2.0)
  - `nisqa_mos_only.tar` — MOS only (separate model, scores differ slightly)
  - `nisqa_tts.tar` — TTS naturalness only (do not use for denoising)

## Quick run

```bash
bash .cursor/skills/nisqa-eval/scripts/launch_nisqa_eval.sh <audio_dir> [model_tar]
```

Examples:

```bash
# Multidimensional (recommended for DNS / enhancement)
bash .cursor/skills/nisqa-eval/scripts/launch_nisqa_eval.sh outputs/dns_v1_no_reverb

# MOS-only model
bash .cursor/skills/nisqa-eval/scripts/launch_nisqa_eval.sh outputs/dns_v1_no_reverb nisqa_mos_only.tar
```

Underlying eval logic: `src/sense/eval/eval_nisqa.sh` (invoked inside Docker by the launch script)

## Outputs

In `<audio_dir>`:

- `NISQA_results.csv` — per-file scores
- `NISQA_summary.json` — means (`mos_pred`, optional noi/dis/col/loud, `n`)

For `nisqa_mos_only.tar` without overwriting `nisqa.tar` results, use a subdir or rename:

```bash
# manual: output_dir separate from data_dir
cd src/sense/eval/NISQA
python run_predict.py --mode predict_dir \
  --pretrained_model weights/nisqa_mos_only.tar \
  --data_dir "<audio_dir>" \
  --output_dir "<audio_dir>/_nisqa_mos_only" \
  --num_workers 0 --bs 10
cp "<audio_dir>/_nisqa_mos_only/NISQA_results.csv" "<audio_dir>/NISQA_mos_only_results.csv"
```

## Model choice

| Weight | Use for |
|--------|---------|
| `nisqa.tar` | Transmitted / noisy / denoised speech |
| `nisqa_mos_only.tar` | Same domain, single MOS only |
| `nisqa_tts.tar` | Synthetic TTS/VC naturalness |

`nisqa.tar` and `nisqa_mos_only.tar` are **different trained models**; `mos_pred` values are close but not identical.

## Subset aggregation

Filter `NISQA_results.csv` by filename prefix (`noreverb`, `reverb`, `realrec`, etc.) and average `mos_pred`.

## Metric notes

- Non-reference; scale **not comparable** to DNSMOS OVRL or PESQ
- librosa mel warnings during inference are normal

## Report format

| mos_pred | noi | dis | col | loud |
|----------|-----|-----|-----|------|
| … | … | … | … | … |

State model weight file, `n`, and paths to CSV/JSON.
