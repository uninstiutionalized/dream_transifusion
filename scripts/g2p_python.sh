#!/usr/bin/env bash
# Invoke only CPU G2P preprocessing/checks with its isolated pinned dependencies.
# Run enhance_cfm.train with the normal training Python, after cache preparation.
set -euo pipefail
G2P_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MELO_PHONEME_ROOT="${MELO_PHONEME_ROOT:-$G2P_PROJECT_ROOT/runs/melotts_phonemes_20261203}"
test -s "$MELO_PHONEME_ROOT/container_runtime/manifest.json"
test -x "$MELO_PHONEME_ROOT/container_runtime/bin/espeak-ng"
export PATH="$MELO_PHONEME_ROOT/container_runtime/bin:$PATH"
export PYTHONPATH="$MELO_PHONEME_ROOT/dependencies:$G2P_PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec python "$@"
