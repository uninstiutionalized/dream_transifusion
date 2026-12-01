# Frozen OmniASR CTC latent CFM (2026-11-24)

This experiment replaces the learned semantic branch with the frozen final
hidden state of `OmniASR-CTC-300M-v2`. The checkpoint is
`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/omniASR-CTC-300M-v2` and
has a 320-sample stride at 16 kHz, approximately 50 Hz. The CTC output is
masked with the exact Wav2Vec2 convolution lengths and passed through a learned
`1024 -> 768 -> 512` projector. The projected stream enters the original SenSE
CFM text embedding insertion point; the CFM remains 22 DiT layers, width 1024,
16 heads, and `text_dim=512`.

The CTC encoder and CTC head are frozen. Only the latent projector and CFM DiT
are optimized. The training objective is CFM flow matching only
(`ntp_weight=0`, `fm_weight=1`); condition dropping removes both the CTC text
stream and noisy-Mel condition with probability `0.2`. The shared 10-second
dynamic-frame pipeline is used without internal microbatch splitting.

## Configurations

- Stage 1: `configs/transfusion/ctc_latent_cfm_20k40k_stage1.yaml`
- Stage 2: `configs/transfusion/ctc_latent_cfm_20k40k_stage2.yaml`
- Two-NPU debug: `configs/transfusion/_debug_ctc_latent_cfm_2npu.yaml`
- Output: `runs/ctc_latent_cfm_20k40k/stage1|stage2`

Stage 1 uses semantic/projector and acoustic learning rates `1e-4` with warmup
`5000`; Stage 2 uses `1.5e-5` with no warmup. The semantic learning-rate group
contains only the trainable projector; it does not update CTC parameters.

## Validation and jobs

- Two-NPU debug: `job-179545358818737120097-chenguanyu`, completed on
  `szaic-mlops-npu-0008`. It completed one real update with finite loss and
  gradients, wrote a checkpoint, and peaked at about `7.8 GiB/NPU`.
- Initial 8-NPU run: `job-179545377785488835050-chenguanyu`, submitted as one VC
  task with eight NPUs; failed at update 1000 during validation. The job uses the
  Ascend CFM image, stages the CTC checkpoint to node-local storage, and runs
  the `20k_40k` controller.

The debug device audit confirms the intended placement: the frozen CTC branch
has zero trainable parameters, the projector has `1,182,976` trainable
parameters, and the CFM has `331,666,532`. A 10-second sample produced 499 CTC
hidden frames and 937 valid Mel frames, with both CTC and projector inputs on
the NPU.

## Validation failure and restart

The initial run reached update 1000 on `szaic-mlops-npu-0009` with finite
loss `2.230377` and a final training step of `2.7208 s`. The first validation
then raised `KeyError: 'codes'` in `enhance_joint_cfm/train.py`: the shared
validator used discrete semantic targets to infer batch size, but the CTC
frontend intentionally runs with `targets=False`. This is a validation entry
bug; the recorded failure is not an OOM or a CANN operator error.

The validator now obtains batch size from the common `clean_mel` target.
`tests/test_cfm_validation.py` covers both continuous batches without codes
and discrete batches, including conditioned and dropped modes; both pass.
The original run had `save_every=5000` and no checkpoint at failure, so the
replacement starts from scratch. Original logs remain untouched.

- Current formal restart job: `job-179550841545242398664-chenguanyu`.
- Validation job: `job-179550809465591385284-chenguanyu` completed all 8 ranks'
  training/validation and saved `model_1.pt`, but its launcher then failed
  while reading the next shell command. The launcher file had been edited
  while Bash was reading it, causing `unexpected EOF while looking for
  matching '"'`. No formal training updates ran in that job. The replacement
  reads the entire launcher into a `bash -c` argument before execution, and
  skips the already successful preflight. The preflight checkpoint is not
  used as initialization for the formal experiment.
- Runtime: one VC task, 8 NPUs, 32 CPUs, 384 GiB, `pdgpu-sjtu-ai`, automatically
  placed on `szaic-mlops-npu-0009`; initially verified Running.
- Image: `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`.
- Launcher: `scripts/restart_ctc_cfm_20261124.sh`.
- Output: `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/ctc_latent_cfm_20k40k_restart_20261124/stage1` and `stage2`.
- Initialization: official frozen CTC checkpoint above; fresh projector and
  original 22-layer SenSE DiT. Model, data, loss, and training hyperparameters
  match the initial job.
- Actual per-rank frame budget: **38400**, maximum 128 samples, maximum 10 s;
  8 ranks, accumulation 1. This inherits the existing 10 s configuration;
  it is not the historical 76800-frame configuration.
- LR projector/CFM: stage 1 `1e-4/1e-4`, warmup `5000/5000`; stage 2
  `1.5e-5/1.5e-5`, warmup `0/0`. Condition drop `0.2` for both inputs.
  CFG strength is not applicable to training. Targets are 20000 then 60000
  cumulative updates.
- W&B remains enabled in offline mode under project `Dream-GSR-Transfusion`,
  with run names `ctc_latent_cfm_20k40k_restart_20261124-stage1` and `-stage2`.
- A completed one-update 8-NPU preflight used `_debug_ctc_validation_8npu.yaml`, the same
  full model and a 19200-frame budget, forcing validation and checkpoint
  saving at update 1. Conditioned validation FM loss was `42.401260`, dropped
  validation FM loss `42.447891`, and all 8 ranks reached `TF_COMPLETE`.
  Its log is `validation_preflight.log` under the new output root; formal
  training is recorded in `training.log` and `stage*/train_rank*.jsonl`.

The replacement formal job has entered real training on all eight ranks.
Resolved `stage1/config.json` differs from the failed run only in `output_dir`.
All eight device audits show zero trainable CTC parameters, 1,182,976 trainable
projector parameters and 331,666,532 trainable acoustic parameters on their
assigned NPUs. At update 2, all ranks report finite loss `43.615131`; rank 0
step time is `2.6647 s` (initial startup/compilation step excluded). This is
startup evidence, not a long-term performance benchmark.

## Stage 2 continuation repair (2026-11-24)

The first continuation attempt (`job-179559070350964772343-chenguanyu`) stopped
before training because the historical checkpoint did not contain the frozen
CTC model's `semantic_fm_grad` attribute. The loader now treats a missing
attribute as the historical `False` default, while retaining strict checks for
models that define the flag. The CTC model explicitly declares
`semantic_fm_grad=False` and preserves the saved `noisy_mel_layout=prefix`.

The corrected restart is `job-179559107445934285019-chenguanyu`, a single VC
task with 8 NPUs on `szaic-mlops-npu-0009`. It resumed Stage 2 from
`stage1/model_20000.pt` at cumulative update 20,000 and reached update 20,186
across all ranks with finite losses (recent FM loss about `0.616`) and no new
traceback. Stage 2 remains active toward cumulative update 60,000. Its resolved
settings are semantic/projector LR `1.5e-5`, acoustic LR `1.5e-5`, warmup `0`,
`cond_drop_prob=0.2`, per-rank frame budget `38400`, and maximum audio length
10 seconds.

## Exposure-equivalence correction

The canonical `20k_40k` plan is defined in
`configs/training_step_plans.yaml` as 8 ranks × `76800` Mel frames, or
`614400` nominal global frames per optimizer update. This CTC run used 8 ×
`38400` and therefore exposed each update to only half the canonical audio.
At update 20,000 its cumulative log reports about `17,686` audio hours, while
the comparable S3 22-layer run at the same update reports about `33,888` hours.
Thus the CTC and S3 curves must not be treated as equal-data comparisons.

For a 38400-frame CTC run to see the same canonical exposure, the nominal plan
would require 40,000 Stage 1 updates and 80,000 new Stage 2 updates. The
training entry points now reject a canonical step plan with a mismatched frame
exposure unless the caller explicitly passes `--allow-exposure-mismatch` for a
diagnostic or historical run.
