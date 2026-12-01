#!/usr/bin/env bash
# Run inside a local Ascend container. One process/model per assigned device.
set -euo pipefail
stream_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
stream_model=${1:?MODEL required}
stream_device=${2:?DEVICE required}
stream_output=${3:?absolute output root required}
case "$stream_model" in
  streamfm) stream_env=streamfm_streaming; stream_reference=streamfm_cpu_parallel ;;
  realtime_reuse) stream_env=semamba_streaming; stream_reference=realtime_reuse_cpu ;;
  rt_semamba_kd1) stream_env=semamba_streaming; stream_reference=rt_semamba_kd1_cpu ;;
  rt_semamba_kd8) stream_env=semamba_streaming; stream_reference=rt_semamba_kd8_cpu_parallel ;;
  *) exit 2 ;;
esac
export PYTHONNOUSERSITE=1
unset PYTHONPATH
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
stream_python=/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/$stream_env/bin/python
stream_base=$stream_root/gse_baseline/runs/gse_baseline_urgent_streaming_100ms
stream_job=$stream_output/$stream_model
mkdir -p "$stream_job"
if [[ -e "$stream_job/status.txt" ]]; then
  printf 'Refusing to overwrite existing suite: %s\n' "$stream_job" >&2
  exit 2
fi
trap 'printf "failed exit=%s stage=%s\n" "$?" "$stream_stage" > "$stream_job/status.txt"' ERR
cd "$stream_root"
stream_stage=urgent10
printf 'running %s pid=%s device=%s\n' "$stream_stage" "$$" "$stream_device" > "$stream_job/status.txt"
"$stream_python" -m gse_baseline.streaming.run --model "$stream_model" --device "$stream_device" \
  --manifest "$stream_base/manifests/urgent10.json" --output "$stream_job/urgent10" \
  --chunk-ms 100 > "$stream_job/urgent10.log" 2>&1
stream_stage=edges
printf 'running %s\n' "$stream_stage" > "$stream_job/status.txt"
"$stream_python" -m gse_baseline.streaming.run --model "$stream_model" --device "$stream_device" \
  --manifest "$stream_base/manifests/edges.json" --output "$stream_job/edges" \
  --chunk-ms 100 > "$stream_job/edges.log" 2>&1
stream_stage=invariants
printf 'running %s\n' "$stream_stage" > "$stream_job/status.txt"
"$stream_python" -m gse_baseline.streaming.validate --model "$stream_model" --device "$stream_device" \
  --output "$stream_job/invariants.json" > "$stream_job/invariants.log" 2>&1
stream_stage=cpu_npu_parity
printf 'running %s\n' "$stream_stage" > "$stream_job/status.txt"
"$stream_python" -m gse_baseline.streaming.validate \
  --compare "$stream_base/$stream_reference" "$stream_job/urgent10" \
  --output "$stream_job/cpu_npu_parity.json" > "$stream_job/parity.log" 2>&1
"$stream_python" -m gse_baseline.streaming.validate \
  --compare "$stream_base/${stream_model}_edges_cpu" "$stream_job/edges" \
  --output "$stream_job/edges_cpu_npu_parity.json" >> "$stream_job/parity.log" 2>&1
printf 'complete\n' > "$stream_job/status.txt"
