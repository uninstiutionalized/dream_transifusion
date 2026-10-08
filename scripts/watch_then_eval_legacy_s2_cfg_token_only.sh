#!/usr/bin/env bash
# Poll until both inference wav/ dirs are complete, then eval on GPUs 0-3.
# Hardcoded paths — no agent/SSH. Run under nohup/setsid.
set -u
trap '' HUP

WORKDIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
BASE=$WORKDIR/runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep
URG_ROOT=$BASE/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2_cfg_token_only
AATC_ROOT=$BASE/aatc2025_test/cfm_clean24k_ft_legacy_s2_cfg_token_only
URG_WAV=$URG_ROOT/wav
AATC_WAV=$AATC_ROOT/wav
URG_N=1023
AATC_N=300
GPUS_CSV=0,1,2,3
POLL_SEC=60
CLEAN=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/aatc_testset_v1_release/clean
OLD=$BASE/aatc2025_test/cfm_clean24k_ft_winner/eval/delta_cacc
IMG=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:espnet
LOG=$BASE/_watch_eval_legacy_s2_cfg_token_only.log

mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
echo "===== WATCH START $(date -Is) pid=$$ ====="
echo "urgent=$URG_ROOT expect=$URG_N"
echo "aatc=$AATC_ROOT expect=$AATC_N"
echo "gpus=$GPUS_CSV poll=${POLL_SEC}s"

count_wavs() {
  local d=$1
  if [[ ! -d "$d" ]]; then
    echo 0
    return
  fi
  # avoid glob-as-literal when empty
  local n=0
  shopt -s nullglob
  local f
  for f in "$d"/*.wav; do
    n=$((n + 1))
  done
  echo "$n"
}

ready() {
  local root=$1 expect=$2
  local wav=$root/wav
  local n
  n=$(count_wavs "$wav")
  [[ "$n" -eq "$expect" ]] || return 1
  [[ -s "$root/summary.json" ]] || return 1
  return 0
}

# ---- poll until both ready (stable across two polls) ----
stable=0
while true; do
  urg_n=$(count_wavs "$URG_WAV")
  aatc_n=$(count_wavs "$AATC_WAV")
  urg_ok=0
  aatc_ok=0
  ready "$URG_ROOT" "$URG_N" && urg_ok=1
  ready "$AATC_ROOT" "$AATC_N" && aatc_ok=1
  echo "[$(date -Is)] poll urg=$urg_n/$URG_N ok=$urg_ok  aatc=$aatc_n/$AATC_N ok=$aatc_ok  stable=$stable"

  if [[ "$urg_ok" -eq 1 && "$aatc_ok" -eq 1 ]]; then
    stable=$((stable + 1))
    if [[ "$stable" -ge 2 ]]; then
      echo "[$(date -Is)] both wav dirs ready and stable"
      break
    fi
  else
    stable=0
  fi
  sleep "$POLL_SEC"
done

fail=0

# ---- 1) URGENT full eval ----
URG_EVAL=$URG_ROOT/eval
mkdir -p "$URG_EVAL"
echo "===== [urgent] START $(date -Is) ====="
if bash "$WORKDIR/scripts/eval_urgent2026_2gpu.sh" "$URG_WAV" "$GPUS_CSV" \
    >"$URG_EVAL/_quality.nohup.out" 2>&1; then
  echo "===== [urgent] END $(date -Is) fail=0 ====="
else
  echo "===== [urgent] END $(date -Is) fail=1 ====="
  fail=1
fi

# ---- 2) AATC quality + delta CAcc (reuse clean LID+ASR) ----
AATC_EVAL=$AATC_ROOT/eval
DELTA=$AATC_EVAL/delta_cacc
mkdir -p "$DELTA" "$AATC_EVAL"
cp -a "$OLD"/utt2lang.json "$OLD"/transcripts.clean.*.jsonl "$DELTA"/
printf '%s\n' "reused clean LID+ASR from $OLD" >"$DELTA/_reused_clean_from.txt"
echo "===== [aatc] START $(date -Is) ====="

bash "$WORKDIR/scripts/eval_aatc_quality_spksim.sh" "$AATC_WAV" "$GPUS_CSV" \
  >"$AATC_EVAL/_quality.nohup.out" 2>&1 &
qpid=$!

{
  trap '' HUP
  IFS=',' read -r -a GPUS <<<"$GPUS_CSV"
  N=${#GPUS[@]}
  echo "===== asr-enhanced START $(date -Is) n=$N gpus=${GPUS[*]} =====" | tee "$DELTA/_asr-enhanced.log"
  pids=()
  i=1
  for gpu in "${GPUS[@]}"; do
    docker run --rm --gpus "device=${gpu}" -e CUDA_VISIBLE_DEVICES=0 -w "$WORKDIR" "$IMG" \
      python -m evaluation.aatc_delta_cacc \
        --clean-dir "$CLEAN" \
        --enhanced-dir "$AATC_WAV" \
        --output-dir "$DELTA" \
        --device cuda \
        --phase asr-enhanced \
        --num-splits "$N" \
        --job "$i" \
        --resume \
      >"$DELTA/_asr-enhanced.job${i}.gpu${gpu}.log" 2>&1 &
    pids+=($!)
    i=$((i + 1))
  done
  dfail=0
  for pid in "${pids[@]}"; do
    wait "$pid" || dfail=1
  done
  echo "===== asr-enhanced END $(date -Is) fail=$dfail =====" | tee -a "$DELTA/_asr-enhanced.log"
  if [[ "$dfail" -eq 0 ]]; then
    docker run --rm -w "$WORKDIR" "$IMG" \
      python -m evaluation.aatc_delta_cacc \
        --clean-dir "$CLEAN" \
        --enhanced-dir "$AATC_WAV" \
        --output-dir "$DELTA" \
        --phase score \
        --resume | tee "$DELTA/_score.log"
  fi
  echo "===== DELTA_CACC DONE $(date -Is) fail=$dfail =====" | tee -a "$DELTA/_asr-enhanced.log"
  exit "$dfail"
} >"$DELTA/_run.nohup.out" 2>&1 &
dpid=$!

qfail=0
dfail=0
wait "$qpid" || qfail=1
wait "$dpid" || dfail=1
echo "===== [aatc] END $(date -Is) quality_fail=$qfail delta_fail=$dfail ====="
[[ "$qfail" -eq 0 && "$dfail" -eq 0 ]] || fail=1

echo "===== WATCH DONE $(date -Is) fail=$fail ====="
exit "$fail"
