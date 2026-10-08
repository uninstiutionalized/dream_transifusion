#!/usr/bin/env bash
# Fresh two-stage experiment: 50k balanced + 100k hard, total 150k updates.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
bridge_stage1="runs/train_s3_mot_qwen3_06b_bridge_24k_stage1"
bridge_stage2="runs/train_s3_mot_qwen3_06b_bridge_24k_stage2"
if [[ -e "$bridge_stage1/config.json" || -e "$bridge_stage2/config.json" ]]; then
    echo "An experiment already exists. Use train_mot_gse_bridge.sh --resume <checkpoint> explicitly." >&2
    exit 1
fi
mkdir -p "$bridge_stage1"
bash scripts/train_mot_gse_bridge.sh > "$bridge_stage1/train.log" 2>&1
mkdir -p "$bridge_stage2"
# Retain the exact probe waveform across stages for comparable diagnostics.
cp "$bridge_stage1/flow_probe_input.pt" "$bridge_stage2/flow_probe_input.pt"
bash scripts/train_mot_gse_bridge.sh \
    --config configs/mot/train_qwen3_mot_gse_bridge_24k_stage2.yaml \
    --resume "$bridge_stage1/latest.pt" > "$bridge_stage2/train.log" 2>&1
