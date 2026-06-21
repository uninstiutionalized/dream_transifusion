---
name: dnsmos-eval
description: >-
  Runs DNSMOS (SIG, BAK, OVRL, P808) non-reference evaluation on a directory of
  wav files using SenSE eval_dnsmos.py in Docker. Use when the user asks for
  DNSMOS, OVRL, SIG, BAK, or non-ref speech quality on enhanced outputs.
---

# DNSMOS Evaluation (SenSE)

## Prerequisites

- Docker: `docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2`
- ONNX models: `/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/DNSMOS/DNSMOS`
  (`sig_bak_ovr.onnx`, `model_v8.onnx`)
- Script: `src/sense/eval/eval_dnsmos.py`
- **No clean reference** required

## Quick run

```bash
bash .cursor/skills/dnsmos-eval/scripts/launch_dnsmos_eval.sh <audio_dir>
```

Example:

```bash
bash .cursor/skills/dnsmos-eval/scripts/launch_dnsmos_eval.sh outputs/dns_v1_no_reverb
```

## Outputs

In `<audio_dir>`:

- `_dnsmos.csv` — per-file + Average row
- `_dnsmos.json` — means: SIG, BAK, OVRL

## Metric notes

| Field | Meaning |
|-------|---------|
| SIG | Speech quality |
| BAK | Background noise quality |
| OVRL | Overall (not average of SIG+BAK) |
| P808_MOS | P.808 MOS |

Audio is resampled to **16 kHz** inside DNSMOS. Scores are **not comparable** to NISQA or PESQ scales.

## Subset aggregation

If filenames share prefixes (e.g. `noreverb_`, `reverb_`, `realrec_`), filter `_dnsmos.csv` and average OVRL/SIG/BAK per subset.

## Manual docker

```bash
docker run --rm -w "$PROJECT" -v /hpc_stor03:/hpc_stor03 -v /aistor:/aistor \
  docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2 bash -lc '
export PYTHONPATH=src PYTHONNOUSERSITE=1
python src/sense/eval/eval_dnsmos.py \
  -t "<audio_dir>" \
  -d "/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/DNSMOS/DNSMOS" \
  -o "<audio_dir>/_dnsmos.csv"
'
```

## Report format

| SIG | BAK | OVRL | P808 |
|-----|-----|------|------|
| … | … | … | … |

State `n` files and result file paths.
