#!/usr/bin/env bash
# Same scoring definitions as the Dream-2-step URGENT comparison.
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
OUT=${1:?inference directory}
EVAL=${2:-$OUT/eval_ascend}
cd "$WORKDIR"
mkdir -p "$EVAL"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DNSMOS_BACKEND=onnx DNSMOS_FORCE_CPU=1 DNSMOS_ORT_INTRA_THREADS=1 DNSMOS_ORT_INTER_THREADS=1
VIEW="$(mktemp -d /tmp/urgent-quality.XXXXXX)"
dns_pid=
cleanup() {
  if [[ -n "$dns_pid" ]]; then
    wait "$dns_pid" || true
  fi
  find "$VIEW" -maxdepth 1 -type l -delete
  rmdir "$VIEW"
}
trap cleanup EXIT
for wav in "$OUT"/fileid_*.wav; do
  test -f "$wav"
  ln -s "$wav" "$VIEW/$(basename "$wav")"
done
test "$(find "$VIEW" -maxdepth 1 -type l -name 'fileid_*.wav' | wc -l)" -eq 1023
echo '[DNSMOS] CPU ONNX, 1023 files, 8 workers'
python -m evaluation.dnsmos --testset_dir "$VIEW" \
  --csv_path "$EVAL/_dnsmos.csv" --workers 8 >"$EVAL/dnsmos.log" 2>&1 &
dns_pid=$!
echo '[UTMOS] npu:0, one file at a time'
python -m evaluation.utmos --testset-dir "$VIEW" --device npu:0 \
  --output-dir "$EVAL" --cache-dir "$WORKDIR/evaluation/UTMOS_CACHE" \
  >"$EVAL/utmos.log" 2>&1
echo '[NISQA] npu:0, batch size 8'
python -m evaluation.nisqa --testset-dir "$VIEW" --device npu:0 \
  --output-dir "$EVAL" --repo-path "$WORKDIR/evaluation/NISQA" \
  --model-path "$WORKDIR/evaluation/NISQA/weights/nisqa.tar" \
  --batch-size 8 --num-workers 0 >"$EVAL/nisqa.log" 2>&1
wait "$dns_pid"
dns_pid=
test -s "$EVAL/_dnsmos.json"
test -s "$EVAL/_utmos.json"
test -s "$EVAL/_nisqa.json"
echo '[DONE] URGENT quality'
