#!/usr/bin/env bash
# Full pipeline: infer + eval for DNS V1 no_reverb and with_reverb (background).
set -euo pipefail

PROJECT="/hpc_stor03/sjtu_home/yiwei.guo/remote/code/SenSE"
SCRIPTS="${PROJECT}/scripts"
LOGDIR="${PROJECT}/logs/dns_v1_synthetic_pipeline_$(date +%Y%m%d_%H%M%S)"
GPUS=(2 3 4 5 6 7)

mkdir -p "$LOGDIR"

nohup bash -lc "
set -euo pipefail
PIPE_LOG=\"$LOGDIR/pipeline.log\"
exec >\"\$PIPE_LOG\" 2>&1

wait_infer() {
  local subset=\"\$1\"
  local infer_logdir=\"\$2\"
  echo \"[wait] infer \$subset...\"
  while true; do
  done_count=0
  for g in ${GPUS[*]}; do
    if grep -q 'Done batch inference' \"\$infer_logdir/gpu\$g.log\" 2>/dev/null; then
      done_count=\$((done_count+1))
    fi
  done
  n=\$(ls \"$PROJECT/outputs/dns_v1_\${subset}\"/*.wav 2>/dev/null | wc -l)
  echo \"\$(date +%H:%M:%S) \$subset: \$n/150 wavs, gpus_done=\$done_count/6\"
  if [ \"\$done_count\" -eq 6 ] && [ \"\$n\" -ge 150 ]; then
    break
  fi
  if grep -q Traceback \"\$infer_logdir/gpu\"*.log 2>/dev/null; then
    if [ \"\$done_count\" -eq 0 ]; then
      echo \"[error] infer failed, check \$infer_logdir\"
      exit 1
    fi
  fi
  sleep 60
  done
  echo \"[done] infer \$subset\"
}

for SUBSET in no_reverb with_reverb; do
  echo \"===== START \$SUBSET infer =====\"
  infer_out=\$(bash \"$SCRIPTS/launch_dns_v1_synthetic_infer.sh\" \"\$SUBSET\")
  echo \"\$infer_out\"
  infer_log=\$(echo \"\$infer_out\" | grep 'infer logdir=' | sed 's/.*infer logdir=//')
  wait_infer \"\$SUBSET\" \"\$infer_log\"
  echo \"===== START \$SUBSET eval =====\"
  bash \"$SCRIPTS/launch_dns_v1_synthetic_eval.sh\" \"\$SUBSET\"
  eval_log=\$(ls -td \"$PROJECT/logs/dns_v1_\${SUBSET}_eval_*\" | head -1)/eval.log
  while ! grep -q 'ALL DONE' \"\$eval_log\" 2>/dev/null; do sleep 20; done
  echo \"[done] eval \$SUBSET\"
done

echo \"===== PIPELINE ALL DONE =====\"
echo \"outputs: outputs/dns_v1_no_reverb outputs/dns_v1_with_reverb\"
" > "${LOGDIR}/nohup.out" 2>&1 &

cat > "${LOGDIR}/README.txt" <<EOF
DNS V1 synthetic full pipeline launched at $(date)
Pipeline log: ${LOGDIR}/pipeline.log
Nohup: ${LOGDIR}/nohup.out

Outputs:
  outputs/dns_v1_no_reverb/
  outputs/dns_v1_with_reverb/

Monitor:
  tail -f ${LOGDIR}/pipeline.log
EOF

echo "[launch] pipeline pid=$! log=${LOGDIR}/pipeline.log"
