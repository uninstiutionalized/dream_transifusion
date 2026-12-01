# Native Audio DLM-CFM full-step semantic-mask A/B

> 2026-11-30归档说明：本文引用的闲置smoke/debug/性能测试原输出已清理，小型配置和日志摘要保留。见[本次清理记录](inventory_20261130/CLEANUP.md)。

## Purpose

Measure the device-side semantic mask in the original serial training path.
The benchmark does not use the experimental stream pipeline and does not write
checkpoints.

## Setup

- Image/container: `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`, container `495519a6f877`
- Hardware: one local node, NPU 0--5 (6 ranks); NPU 6--7 were occupied by vLLM
- Replacement config: `configs/transfusion/native_latent_cfm_cfm_only_20k40k_stage1.yaml`
- Step plan: `20k_40k`, Stage 1
- Batch: `frames_per_rank=38400`, `max_seconds=10`, direct serial forward/backward/optimizer update
- Updates: 4 fresh benchmark updates per condition; update 1 includes first-use compilation and data startup
- Timing: the synchronous `TF_STEP.step_s`, with the slowest rank determining each update wall time

Commands used the same code and data, changing only `TRANSFUSION_FAST_MASK`:

```bash
TRANSFUSION_FAST_MASK=1 accelerate launch --num_processes 6 -m enhance_joint_cfm.train \
  --config configs/transfusion/native_latent_cfm_cfm_only_20k40k_stage1.yaml \
  --step-plan 20k_40k --benchmark --stop-after-updates 4 \
  --allow-world-size-mismatch

TRANSFUSION_FAST_MASK=0 accelerate launch --num_processes 6 -m enhance_joint_cfm.train \
  --config configs/transfusion/native_latent_cfm_cfm_only_20k40k_stage1.yaml \
  --step-plan 20k_40k --benchmark --stop-after-updates 4 \
  --allow-world-size-mismatch
```

## Result

The first update is excluded from the steady-state average.

| condition | update 2 | update 3 | update 4 | steady max-rank mean |
|---|---:|---:|---:|---:|
| device mask (`TRANSFUSION_FAST_MASK=1`) | 6.596 s | 6.502 s | 6.543 s | **6.547 s/step** |
| original host mask (`TRANSFUSION_FAST_MASK=0`) | 6.803 s | 6.964 s | 6.933 s | **6.900 s/step** |

The full serial step therefore saves about **0.353 s**, or **5.1%** wall time;
step throughput improves by about **5.4%**. The isolated mask construction had
a larger 24--25% improvement because it measures only mask generation. In a
complete training step, attention, MatMul, backward, communication, frontend,
and optimizer time dilute that gain.

Logs:

- `runs/native_formal_fastmask6_20261117.log`
- `runs/native_formal_oldmask6_20261117.log`

Both runs completed all four updates. The launcher returned a nonzero status
during DataLoader-worker shutdown (`signal: Aborted`) after `TF_COMPLETE`; no
update or checkpoint was lost because this was a benchmark run.
