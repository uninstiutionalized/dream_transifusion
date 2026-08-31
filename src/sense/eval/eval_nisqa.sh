#!/usr/bin/env bash
# Non-reference NISQA on a directory of wav files (uses official gabrielmittag/NISQA).
# Requires: src/sense/eval/NISQA with weights/*.tar (no extra downloads).
# Works in docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-sense:v1.2 without image changes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
NISQA_ROOT="${NISQA_ROOT:-$SCRIPT_DIR/NISQA}"
AUDIO_DIR="${1:?usage: $0 <audio_dir> [pretrained_model_tar]}"
MODEL="${2:-nisqa.tar}"
MODEL_PATH="$NISQA_ROOT/weights/$MODEL"

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Missing weights: $MODEL_PATH"
  exit 1
fi

cd "$NISQA_ROOT"
python run_predict.py \
  --mode predict_dir \
  --pretrained_model "weights/$MODEL" \
  --data_dir "$AUDIO_DIR" \
  --num_workers 0 \
  --bs 10 \
  --output_dir "$AUDIO_DIR"

RESULTS="$AUDIO_DIR/NISQA_results.csv"
if [[ ! -f "$RESULTS" ]]; then
  echo "Expected results not found: $RESULTS"
  exit 1
fi

python3 - <<PY
import json
import pandas as pd
from pathlib import Path

results = Path("$RESULTS")
df = pd.read_csv(results)
summary = {"n": len(df)}
for col in ("mos_pred", "noi_pred", "dis_pred", "col_pred", "loud_pred"):
    if col in df.columns:
        summary[col] = round(df[col].mean(), 3)
out = results.parent / "NISQA_summary.json"
out.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print(f"per-file: {results}")
print(f"summary:  {out}")
PY
