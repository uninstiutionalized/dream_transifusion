---
name: speaker-sim-eval
description: >-
  Computes speaker similarity (SPK-SIM) via WavLM+ECAPA cosine similarity between
  enhanced audio and a reference (clean or noisy) using SenSE eval_metrics.py.
  Use when the user asks for SIM, speaker similarity, SPK-SIM, or voice
  preservation vs clean or vs noisy input.
---

# Speaker Similarity (SPK-SIM) Evaluation (SenSE)

## Prerequisites

- Docker: `docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2` (**GPU required**)
- Checkpoint: `ckpts/wavlm_large_finetune.pth` (or `src/sense/checkpoints/wavlm_finetune/wavlm_large_finetune.pth`)
- Set `HOME` for s3prl cache: `/hpc_stor03/sjtu_home/yiwei.guo`
- Script: `src/sense/eval/eval_metrics.py` with `-e sim`

## Meta.scp format

Three columns per line (space-separated):

```
<utt_id> <reference_wav_for_SIM> <third_column_ignored_for_sim>
```

`eval_metrics` loads enhanced audio as `<enhanced_dir>/<utt_id>.wav` and compares to **column 2** (reference embedding).

### vs clean reference

Column 2 = clean GT path:

```
clnsp126_...fileid_0 /path/to/clean/clean_fileid_0.wav /path/to/noisy/...
```

Use existing meta e.g. `meta/dns_v1_synthetic/no_reverb.meta.scp`.

### vs noisy input

Column 2 = noisy path (duplicate noisy in col 2 and 3):

```
clnsp126_...fileid_0 /path/to/noisy/clnsp126_....wav /path/to/noisy/clnsp126_....wav
```

Generate from clean-ref meta:

```python
from pathlib import Path
for line in Path("no_reverb.meta.scp").read_text().splitlines():
    fid, clean, noisy = line.split()
    print(f"{fid} {noisy} {noisy}")
```

Save as e.g. `meta/dns_v1_synthetic/no_reverb_sim_vs_noisy.meta.scp`.

## Quick run

```bash
bash .cursor/skills/speaker-sim-eval/scripts/launch_speaker_sim_eval.sh <meta.scp> <enhanced_dir> [gpu_id]
```

Examples:

```bash
# Enhanced vs clean
bash .cursor/skills/speaker-sim-eval/scripts/launch_speaker_sim_eval.sh \
  meta/dns_v1_synthetic/no_reverb.meta.scp \
  outputs/dns_v1_no_reverb 0

# Enhanced vs noisy — rename output after run to avoid overwrite
bash .cursor/skills/speaker-sim-eval/scripts/launch_speaker_sim_eval.sh \
  meta/dns_v1_synthetic/no_reverb_sim_vs_noisy.meta.scp \
  outputs/dns_v1_no_reverb 0
mv outputs/dns_v1_no_reverb/_sim_results.jsonl \
   outputs/dns_v1_no_reverb/_sim_vs_noisy_results.jsonl
```

## Outputs

- `<enhanced_dir>/_sim_results.jsonl` — per-file JSON lines + final line `SIM: <mean>`
- Cosine similarity in **[-1, 1]**, higher = more similar speaker

## Processing

- Resamples both sides to **16 kHz**
- Mean over all matched utterances

## Report format

| Reference | SIM |
|-----------|-----|
| clean | x.xxx |
| noisy | x.xxx |

Include `n` samples and result file path.

## Blind / no-reference sets

For blind test (no clean), only **vs noisy** (or vs input) is valid unless a separate enrollment reference exists.
