# OmniASR CTC latent CFM canonical exposure (2026-11-25)

This run replaces the 2024-11-24 diagnostic run that used half of the
canonical frame exposure.  The CTC encoder is frozen and provides its 50 Hz
last hidden state to the original 22-layer SenSE CFM through the
`1024 -> 768 -> 512` projector.  The CFM acoustic branch is trainable.

## Configuration

- Stage 1: `configs/transfusion/ctc_latent_cfm_20k40k_stage1.yaml`
- Stage 2: `configs/transfusion/ctc_latent_cfm_20k40k_stage2.yaml`
- CTC checkpoint: `/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/omniASR-CTC-300M-v2`
- Data: Emilia frame-pairs, unified 10 s cap, NPU spectral frontend
- Batch: 8 NPUs, `76800` Mel frames/rank/update, `614400` global frames/update,
  no internal microbatch splitting
- Curriculum: Stage 1 20,000 updates, Stage 2 40,000 new updates, 60,000
  cumulative updates
- Stage 1 optimizer: semantic/acoustic LR `1e-4`, warmup `5000`
- Stage 2 optimizer: semantic/acoustic LR `1.5e-5`, warmup `0`
- `cond_drop_prob=0.2`, `pred_condition_prob=0.0`
- Formal output: `runs/ctc_latent_cfm_20k40k_canonical_20261125/`

## Validation and job

The 8-NPU smoke used the same 76800-frame batch and completed 10+10 updates
on `szaic-mlops-npu-0009`.  It reached about 21.54 GiB peak allocated memory,
with no OOM or HCCL error.  The first update took about 30--36 seconds while
kernels warmed up; subsequent updates were about 5--8 seconds.

Formal VC job: `job-179560031468207777719-chenguanyu`, single task with 8 NPUs
on `szaic-mlops-npu-0009`.  At registration it passed the canonical exposure
check (`actual_global_frames_per_update=614400`, ratio `1.0`) and reached
Stage 1 update 7 without error.

The stopped diagnostic job
`job-179559107445934285019-chenguanyu` used `38400` frames/rank and is retained
only as a half-exposure diagnostic; its loss and update counts must not be
compared directly with the canonical S3/CFM baselines.
