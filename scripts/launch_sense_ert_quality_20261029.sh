#!/usr/bin/env bash
# One VC task with eight NPUs; execute the archived SenSE source for this run.
set -euo pipefail
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
RUN_DIR=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/sense_paper_ert_quality_full_noise_87500_8npu_20261029
cd "$RUN_DIR/source"
export PYTHONPATH="$RUN_DIR/source/src:$RUN_DIR/python_deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export CFM_CPU_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
python -c 'from torch.utils.tensorboard import SummaryWriter' || \
  python -m pip install --target "$RUN_DIR/python_deps" --no-deps \
    tensorboard==2.21.0 absl-py==2.5.1 grpcio==1.85.0 markdown==3.10.3 \
    tensorboard-data-server==0.7.2 werkzeug==3.1.9
python - <<'PY'
import json, socket, torch, torch_npu
from pathlib import Path
assert torch.npu.is_available() and torch.npu.device_count() == 8
info = {"hostname": socket.gethostname(), "npu_count": torch.npu.device_count(),
        "torch": torch.__version__, "torch_npu": torch_npu.__version__}
Path('../allocation.json').write_text(json.dumps(info, indent=2) + '\n')
print('ALLOCATION ' + json.dumps(info), flush=True)
PY
exec accelerate launch --multi_gpu --num_machines 1 --num_processes 8 \
  --mixed_precision bf16 --num_cpu_threads_per_process 4 --main_process_port 29649 \
  --tee 3 --log_dir "$RUN_DIR/rank_logs" \
  -m sense.train.train_cfm_paper --config "$RUN_DIR/config.yaml" --output "$RUN_DIR"
