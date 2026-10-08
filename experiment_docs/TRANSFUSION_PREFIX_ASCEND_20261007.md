# Transfusion noisy Mel prefix acceptance — 2026-10-07

Historical result: these runs used detached semantic K/V, which was corrected
after user review. Their passing tests do **not** establish the requested joint
FM-to-semantic gradient behavior. See the
[joint-gradient correction and acceptance](TRANSFUSION_JOINT_ASCEND_20261007.md).
Current prefix YAMLs enable joint gradients; exact old settings remain in
each run's saved `config.json` (missing `semantic_fm_grad` resolves to false).

Architecture: [Transfusion GSE](../docs/TRANSFUSION_GSE.md). This is a separate
prefix experiment, preserving the original concat acceptance and checkpoints.
`use_noisy_mel` controls only observed Mel tokens, never Whisper/BOS/S3.
Only flow frames receive regression loss and ODE updates; the starting state
is Gaussian. The semantic NTP and detached semantic K/V design is unchanged.

## Environment and planned checks

- Image: `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`.
- Partition/node: `pdgpu-sjtu-ai` / `szaic-mlops-npu-0004`; Ascend 910B4.
- One VC task; single-card acceptance uses 1 NPU, 8 CPUs, 96G RAM, 4 CPU threads.
- Home mounted at `/aistor/sjtu/hpc_stor01/home/chenguanyu` at the same container path.
- CANN sourced; Qwen safetensors staged in `/tmp/transfusion_qwen3` and selected
  via `TRANSFUSION_QWEN_PATH`. No manual device visibility override.
- Initialization: `/aistor/sjtu/hpc_stor01/home/chenguanyu/llm/Qwen3-0.6B-Base`;
  semantic LoRA r64/alpha128/dropout .05, acoustic full, BF16 autocast.
- Peak semantic/acoustic LR: `5e-5` / `1e-4`; both warmups 1000 updates.
  First three updates: `5e-8, 1e-7, 1.5e-7` / `1e-7, 2e-7, 3e-7`.
- `pred_condition_prob=.2`, `cond_drop_prob=.2`. `--smoke` cycles GT,
  generated and dropped conditions explicitly; these are not empirical .2 frequencies.
- Training CFG strength: not applicable. Inference: Euler 8, CFG .5, no CLI override.

Single-card commands use `configs/transfusion/smoke_prefix.yaml` (prefix on)
and `configs/transfusion/qwen3_06b_prefix_no_noisy.yaml` (prefix off), overriding
the latter to batch 1, 2 seconds and 3 updates. Both start fresh from Qwen.
Output root: `runs/transfusion_prefix_acceptance_20261007/`.
The prefix-on config also validates all three condition modes at update 3.

Online training data index:
`runs/sense_cfm_data_index/data_clean24k_indexed.yaml`, with
`configs/sense_cfm_ascend/v2_unified.yaml` online degradation.
Inference reuses `runs/transfusion_acceptance_20261007/inputs/`:
real LibriTTS-R train excerpts, 2 s and 10.05 s, fixed 10 dB Gaussian degradation;
exact source files recorded in that directory's `sources.json`.
Outputs: `train/model_3.pt`, `train_no_noisy/model_3.pt`, `audio/`,
`audio_no_noisy/`, with per-run configs, device audits, JSONL training metrics,
TensorBoard, and inference `manifest.jsonl` / `summary.json` under the output root.
Unit/Ascend regression results are saved in `tests.xml`.

## Job status and results

Single-card parent job: `job-179138096003658041860-chenguanyu`;
task: `job-179138096003658041860-chenguanyu-master-0`.
Final status: Completed (12 m 10 s), 1 NPU on `szaic-mlops-npu-0004`.
CPU/Ascend regression suite: **31 passed**, 20.96 s, no skipped tests. Covers
noisy-Mel-off retaining S3/Whisper, independent CFG dropout, prefix padding and
gradients, flow-only loss/ODE, CPU/NPU numerical parity, old layout loading,
strict mismatch rejection, and both branch optimization modes.
Both real-weight runs completed update 3, passed device/gradient audits and
saved valid `model_3.pt` checkpoints with independent learning rates. Both
inference runs passed `TF_ACCEPT_INFER`: 2 files / 3 chunks each, 24 kHz PCM24,
finite samples, exactly 48,000 and 241,200 samples matching the inputs.
Actual Whisper, semantic, acoustic and vocoder inputs are on NPU; Qwen inputs
are BF16 and Whisper/vocoder inputs FP32. The short utterance's acoustic
sequence is 374 frames with noisy Mel and 187 without; both feed exactly 187
Mel frames into BigVGAN. No full-length training was launched by these checks.

Profile parent job: `job-179138116541820573065-chenguanyu`, Completed (5 m 36 s) on the same
node, one task / 1 NPU / 8 CPUs / 96G. Sequential fresh-Qwen comparisons of
`qwen3_06b_prefix.yaml`, `qwen3_06b_prefix_no_noisy.yaml`, `qwen3_06b.yaml` use
10 s LibriTTS-R fixtures, batch 2, GT mode, 3 warmups + 5 measured updates each.
LR/warmup/probability config matches above; forced GT means actual dropout is
zero in the benchmark. No CFG, no saved trained checkpoint. Outputs are
`profile_prefix/`, `profile_no_noisy/`, `profile_concat/` under the acceptance
root, with `timing_rank0.jsonl` and `summary_rank0.json` (including exact fixture
sources). Prefix additionally captures two diagnostic forward/backward passes
under `profile_prefix/trace_rank0/`, excluded from timed results.

Four-card smoke submitted after successful single-card updates/validation.
One task / 4 NPUs / 16 CPUs / 384G on the same fixed node; four local Accelerate
processes, never cross-node. `smoke_prefix.yaml`, per-rank batch 1, global 4,
2 s audio, same LR/warmup/probabilities; forced modes differ across ranks.
Fresh Qwen -> update 3, save/validate, stage `model_3.pt` on local disk, resume
to update 4 (`semantic_lr=2e-7`, `acoustic_lr=4e-7`). Output:
`runs/transfusion_prefix_acceptance_20261007/train_4npu/`; targets are
`model_3.pt`, `model_4.pt`, four rank JSONL/device-audit files and TensorBoard.
Parent job: `job-179138122777210198053-chenguanyu`; task suffix `-master-0`.
Final status: Completed (7 m 48 s), one task with 4 NPUs on `szaic-mlops-npu-0004`;
logs show all four local ranks on `npu:0`, `npu:1`, `npu:2`, `npu:3`.
All ranks completed three updates and reduced validation, restored update 3,
then completed update 4 with finite losses and the expected learning rates.
`TF_ACCEPT_TRAIN` passed for world size 4 at both save points. The first update
after each process launch includes setup/data/kernel costs and is excluded
from steady-state performance claims. Final checkpoint:
`runs/transfusion_prefix_acceptance_20261007/train_4npu/model_4.pt`.

These short checkpoints test training, persistence and generation correctness;
they do not establish enhancement quality. No DNSMOS/NISQA/ASR quality scores
were measured. Historical concat checkpoints remain unchanged and load through
their saved architecture; loading one into the new prefix layout is rejected.

## Measured placement and speed

All three profile runs completed. Measurements include spectral frontend,
S3, Whisper, NTP + FM forward/backward and optimizer, with synchronization at
stage boundaries. Each row is 10 s audio, batch 2, GT conditioning, 3 excluded
warmups + 5 measured updates. No AR generation is included in these GT rows.

| Layout | Acoustic frames | Mean s/update | P50 s/update | Mean audio s/s | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noisy Mel sequence prefix | 1874 | 1.387 | 1.295 | 14.415 | 11.63 |
| Prefix layout, noisy Mel disabled | 937 | 1.436 | 1.332 | 13.929 | 11.48 |
| Historical feature concat | 937 | 1.576 | 1.469 | 12.693 | 11.48 |

These short measurements show no abnormal slowdown from the prefix. They do
not establish an architectural speedup: other acceptance tasks shared the
node's host resources, each set has only five measured updates, and isolated
timing spikes are retained in the mean. Prefix attention has more work and
its memory use increases; larger batches/lengths need separate measurement.
The sequential AR cost remains; 2 s single-card predicted smoke updates took
8.22 s with noisy Mel and 8.56 s without. Those are execution checks, not a
warmed performance distribution or evidence of long-training throughput.

Runtime input hooks confirm that **both** on/off settings keep the semantic
input at `[2,1001,1024]` on NPU in BF16. Only the acoustic input changes from
`[2,1874,1024]` to `[2,937,1024]`. Regression tests also confirm changing S3 or
Whisper changes the velocity with noisy Mel disabled, and changing the
disabled noisy Mel does not. The regression head sees only 937 flow frames.
Whisper inputs and weights remain FP32; trainable parameter storage remains
FP32. S3 input/model/output, both Qwen branches, learned projections and all
trainable gradients passed the NPU audit. Necessary spectral DSP remains CPU;
mean host-to-device transfer for the prefix case was 0.0027 s/update.

Prefix trace:
`profile_prefix/trace_rank0/job-179138116541820573065-chenguanyu-master-0_11_20261007135410232_ascend_pt/ASCEND_PROFILER_OUTPUT/`
under the acceptance root. `kernel_details.csv` records 16,816 NPU kernels,
including FlashAttention forward/backward, MatMul, RMSNorm and RMSNormGrad.
`step_trace_time.csv` records 0.484 s device computing in a 1.475 s traced stage
(32.8% kernel-busy fraction, not peak FLOP utilization). Small-batch host
dispatch overhead still exists; no whole-model/encoder CPU fallback was found.
Stage timings and actual devices/dtypes/shapes are in each profile's
`summary_rank0.json`; raw measured and warmup rows are in `timing_rank0.jsonl`.
