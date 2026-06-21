---
name: pesq-estoi-eval
description: >-
  Computes intrusive PESQ and ESTOI for speech enhancement outputs vs clean
  reference in the SenSE Docker environment. Use when the user asks for PESQ,
  ESTOI, intrusive metrics, or paired clean-reference evaluation on enhanced wav
  directories.
---

# PESQ + ESTOI Evaluation (SenSE)

## Prerequisites

- Docker image: `docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2`
- Project root: `/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE`
- Enhanced and clean wavs paired by **identical basename** (e.g. `p232_001.wav`)
- Script: `src/sense/eval/intrusive_se_metrics.py`

## Quick run

```bash
bash .cursor/skills/pesq-estoi-eval/scripts/launch_pesq_estoi_eval.sh <enhanced_dir> <clean_gt_dir>
```

Example:

```bash
bash .cursor/skills/pesq-estoi-eval/scripts/launch_pesq_estoi_eval.sh \
  /path/to/enhanced \
  /path/to/clean_testset_wav
```

## Outputs

Written under `<enhanced_dir>`:

- `_intrusive.json` — mean PESQ, ESTOI
- `_intrusive.csv` — per-file scores + Average row

## Alignment behavior

`intrusive_se_metrics.py` automatically:

1. Resamples enhanced audio to the **clean reference sample rate**
2. Truncates or zero-pads enhanced to match clean length

Check length/sr mismatches before reporting if results look suspicious:

```bash
# Compare sr and duration (docker)
python3 -c "
import soundfile as sf
from pathlib import Path
e, c = Path('enh.wav'), Path('clean.wav')
ei, ci = sf.info(e), sf.info(c)
print('enh', ei.samplerate, ei.frames/ei.samplerate)
print('clean', ci.samplerate, ci.frames/ci.samplerate)
"
```

Common case: clean at 48 kHz, enhanced at 44.1 kHz with **same duration in seconds**.

## Metric notes

| Metric | Type | Notes |
|--------|------|-------|
| PESQ | Intrusive | WB if ref sr ≥ 16 kHz; computed at ref sr (resamples internally) |
| ESTOI | Intrusive | Extended STOI at reference sample rate |

## Manual docker (if launch script unavailable)

```bash
docker run --rm -w "$PROJECT" -v /hpc_stor03:/hpc_stor03 -v /aistor:/aistor \
  docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2 bash -lc '
export PYTHONPATH=src PYTHONNOUSERSITE=1
python src/sense/eval/intrusive_se_metrics.py \
  --testset_dir "<enhanced_dir>" \
  --gt_dir "<clean_dir>" \
  --json_path "<enhanced_dir>/_intrusive.json" \
  --csv_path "<enhanced_dir>/_intrusive.csv"
'
```

## Report format

Present means from `_intrusive.json`:

| PESQ | ESTOI |
|------|-------|
| x.xxx | x.xxx |

Include `n` pairs matched and output paths.
