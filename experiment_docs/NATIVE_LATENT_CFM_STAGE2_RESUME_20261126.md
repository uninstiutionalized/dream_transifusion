# Native Audio DLM + CFM joint Stage 2 continuation

The user requested continuing the interrupted eight-NPU 20k+40k experiment.
Its parent job `job-179545160457998215441-chenguanyu` completed Stage 1 update
20,000, then exited with code 1 during the Stage 2 launch. The archived
`vc describe` tail confirms the failing Stage 2 command; the full original
traceback is no longer returned by `vc logs`.

## Resume configuration

- Project: `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`.
- Checkpoint: `runs/native_latent_cfm_joint_20k40k/stage1/model_20000.pt`,
  update 20000; contains two Adam parameter groups, eight RNG states, and
  data cursor `[121, 55]`. The original checkpoint is retained unchanged.
- Config: `configs/transfusion/native_latent_cfm_joint_20k40k_stage2.yaml`.
- Architecture: Native Audio DLM 19x768, projector 768 -> 768 -> 512,
  original SenSE CFM 22x1024; CE and CFM weights both 1, CFM gradient enabled.
- Data: `configs/data/emilia_ovrl340_noise_full.yaml`, degradation
  `configs/degradation/v2_stage2_hard.yaml`, dynamic frames, maximum 10 seconds.
- Historical batch: 38400 frames/rank, max 128 samples/rank, eight ranks,
  accumulation 1. This is 307200 nominal frames/update, **half** the canonical
  614400-frame budget. This continuation preserves the original experiment;
  it must not be called exposure-equivalent to canonical S3/CTC 20k+40k runs.
- Stage 2: 40000 new updates, cumulative 20000 -> 60000. Both parameter groups
  start at LR 1.5e-5, cosine floor 0.1, warmup 0. `cond_drop_prob=0.2`,
  `pred_condition_prob=0`. Training `cfg_strength` is not applicable.
- Output: `runs/native_latent_cfm_joint_20k40k/stage2/`.
- Image: `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`.
- Allocation: one VC task, eight NPUs, 32 CPUs, 384G RAM, `pdgpu-sjtu-ai`,
  no fixed node. Home mounted at its unchanged absolute path.
- Launcher: `runs/native_latent_cfm_joint_20k40k/resume_20261126/launch.sh`.
  It accepts `--report-to wandb --wandb-mode offline`, validates config-based
  logging, and invokes the existing two-stage controller with `--resume` and
  `--allow-exposure-mismatch` for this historical run. Stage 1 is skipped.
  The controller copies checkpoint/frontend files once to node-local storage.

## Repairs and validation

Current training rejects this historical half-budget run unless explicitly
enabled. Additionally, its saved config inherited `gt_clean`/`prefix`, although
`NativeLatentCFM` has always implemented `continuous_latent`/`concat`. The
loader now normalizes only this exact legacy pair for `native_latent_cfm`;
config-to-config, parameter, architecture, and gradient checks remain strict.
No weight tensor, model structure, or existing checkpoint is changed.

`tests/test_native_latent_resume.py`: 4 tests passed in the Ascend training
image on CPU. The Stage 2 test restores identical weights and Adam moments,
retains the data cursor and update, and sets both LRs to 1.5e-5. Negative cases
reject changed model depth and mismatched semantic paths, including Qwen.

W&B project: `Dream-GSR-Transfusion`, offline; unique stage run name
`native_latent_cfm_joint_20k40k-stage2`. TensorBoard records original scalars
at cumulative updates under `stage2/tensorboard/`; W&B stays under
`stage2/wandb/`. A run-local TensorBoard 2.21 package is provided in
`resume_20261126/logging_dependencies` and imports are required before launch.
View the live stage logdir through the native TensorBoard workflow in
[TENSORBOARD.md](../docs/TENSORBOARD.md), with a positive reload interval.

## Submission and startup

- First attempt: `job-179567950782700322970-chenguanyu`, single task on
  `szaic-mlops-npu-0006`, failed before model launch because the S3 checkpoint
  symlink still pointed to `code/SenSE`, which had been relocated to
  `code/gse_baseline/SenSE`. No new optimizer updates were executed.
- Repaired only `/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/s3tokenizer`
  to point to the existing relocated `src/S3Tokenizer/s3tokenizer/ckpts`.
  Recorded old/new paths and weight digest in
  `runs/native_latent_cfm_joint_20k40k/resume_20261126/s3_path_repair.json`.
  The ONNX is 522624269 bytes, SHA256
  `23b5a723ed9143aebfd9ffda14ac4c21231f31c35ef837b6a13bb9e5488abb1e`.
- Current continuation job: `job-179567977337494407655-chenguanyu`.
  Submission command/response: `resume_20261126/submission_v2.json`.
- Checkpoint CRC verification passed for all 2116 archive entries (5018972526
  bytes). The local image imported SummaryWriter and W&B with the run-local
  TensorBoard path; the first VC attempt also passed this import check.

Startup verification will be appended once all eight ranks make updates.

## Retry history and current status

- `job-179567950782700322970-chenguanyu`: preflight failed because the stale
  S3 symlink was missing; no updates.
- `job-179567977337494407655-chenguanyu`: entered Stage 2 and reached update
  20,004 on all ranks, then attention allocated 2.44 GiB with only about 0.3
  GiB physically free. This was an NPU allocator-fragmentation OOM; no Stage 2
  checkpoint had been written. Its temporary logs are retained under
  `stage2_failed_20261126_1601/`.
- `job-179568039879223035575-chenguanyu`: preflight rejected the incompatible
  allocator combination `expandable_segments` plus `max_split_size_mb`; no
  updates. Its submission is retained in `submission_v3.json`.
- `job-179568051052487623590-chenguanyu`: the same directory guard stopped a
  retry before training; its temporary output was archived under
  `stage2_failed_20261126_v3/`.
- Current job: `job-179568082242980916737-chenguanyu`, one VC task with eight
  NPUs on `szaic-mlops-npu-0006`, output `stage2/`. It uses only
  `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`. All ranks restored update
  20,000 and reached update 20,007; recent loss is `2.8519`, FM loss `0.5661`,
  step time about `6.44 s`, peak allocated `53.25 GiB`, reserved `54.3 GiB`.
  The current submission is `resume_20261126/submission_v5.json`.

The prior 20,004 updates were not counted twice: the failed run never saved a
checkpoint, and the current run starts from the intact Stage 1 model at update
20,000. Temporary failed-run JSONL and W&B/TensorBoard files remain archived
for diagnosis and are not used as training state.
