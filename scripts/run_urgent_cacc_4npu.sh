#!/usr/bin/env bash
set -euo pipefail
# Backward-compatible name for the canonical URGENT ASR/CAcc runner.
exec "$(dirname "$0")/run_urgent_asr_4npu.sh" "$@"
