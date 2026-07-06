# scripts/env.sh
export PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=${PROJECT_ROOT}:${PROJECT_ROOT}/third_party/wavtokenizer:${PYTHONPATH:-}

export HF_HOME="${HF_HOME:-/root/.cache/huggingface}"
