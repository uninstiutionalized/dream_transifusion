#!/usr/bin/env bash
# Run INSIDE the existing local Ascend Docker container, with the same home mount.
set -euo pipefail
stream_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
stream_conda=/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs
stream_model=${1:?Usage: launch_local.sh MODEL [run.py arguments]}
shift
case "$stream_model" in
  streamfm) stream_env=streamfm_streaming ;;
  realtime_reuse|rt_semamba_kd1|rt_semamba_kd8) stream_env=semamba_streaming ;;
  *) printf 'Unknown model: %s\n' "$stream_model" >&2; exit 2 ;;
esac
export PYTHONNOUSERSITE=1
# Prevent Docker image/user site-packages from shadowing the new Conda environment.
unset PYTHONPATH
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  set -u
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
cd "$stream_root"
exec "$stream_conda/$stream_env/bin/python" -m gse_baseline.streaming.run --model "$stream_model" "$@"
