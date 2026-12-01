#!/usr/bin/env bash
set -euo pipefail
BACKEND=$1; CFM_CONFIG=$2; CFM_CKPT=$3; INPUT=$4; CLEAN=$5; OUT=$6
TOKEN_PERTURB=${7:-clean}; SEED=${8:-0}
MEL_PERTURB=${9:-none}; MEL_SEED=${10:-0}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
TMP_ROOT=$(mktemp -d /tmp/urgent-gt-cfm.XXXXXX)
trap 'rm -rf "$TMP_ROOT"' EXIT
cp "$CFM_CKPT" "$TMP_ROOT/model.pt"
CFM_CKPT=$TMP_ROOT/model.pt
mkdir -p "$OUT"; pids=()
for i in 0 1 2 3; do
  python scripts/infer_urgent_gt_token_cfm_4npu.py --backend "$BACKEND" --cfm-config "$CFM_CONFIG" --cfm-ckpt "$CFM_CKPT" --input-dir "$INPUT" --clean-dir "$CLEAN" --output-dir "$OUT" --worker-index "$i" --workers 4 --token-perturb "$TOKEN_PERTURB" --seed "$SEED" --mel-perturb "$MEL_PERTURB" --mel-seed "$MEL_SEED" >"$OUT/shard$i.log" 2>&1 & pids[$i]=$!
done
status=0; for p in "${pids[@]}"; do wait "$p" || status=1; done
if [[ "$status" -ne 0 ]]; then exit "$status"; fi
for i in 0 1 2 3; do find "$OUT/shard$i" -maxdepth 1 -type f -name 'fileid_*.wav' -exec cp -f {} "$OUT/" \;; done
find "$OUT"/shard* -maxdepth 1 -name manifest.jsonl -print0 | xargs -0 cat >"$OUT/manifest.jsonl" || true
python - "$OUT" "$TOKEN_PERTURB" "$SEED" "$MEL_PERTURB" "$MEL_SEED" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); perturb=sys.argv[2]; seed=int(sys.argv[3]); mel_perturb=sys.argv[4]; mel_seed=int(sys.argv[5]); ss=[]
for p in sorted(out.glob('shard*/summary.json')): ss.append(json.loads(p.read_text()))
(out/'summary.json').write_text(json.dumps({'processed':sum(x.get('processed',0) for x in ss), 'token_perturb': perturb, 'seed': seed, 'mel_perturb': mel_perturb, 'mel_seed': mel_seed, 'shards':ss},indent=2))
PY
exit $status
