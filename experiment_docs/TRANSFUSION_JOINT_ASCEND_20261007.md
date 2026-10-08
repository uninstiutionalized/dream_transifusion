# Transfusion joint FM gradients — 2026-10-07

This corrects the detached semantic K/V in the earlier implementation.
The requested model trains semantic representations with both NTP and FM;
acoustic parameters receive FM gradients. See [architecture](../docs/TRANSFUSION_GSE.md).

## Reference and implementation

Checked local YuE2 commit `1647252d68b70cbead046ffd3f7caf036dde47ee`,
`../YuE/src/yue2/modeling_yue2.py`, `DecoderLayer.forward`: per-type Q/K/V
are merged with `torch.where` and passed through differentiable hybrid
attention. There is no AR-to-NAR K/V detach. The public `nar_velocity` is
decorated with `no_grad` for inference; it is not a training implementation.

Removed K/V detachment in semantic forward; the acoustic forward now preserves
the graph under `semantic_fm_grad: true`. GT and CFG use the NTP semantic graph;
CFG masks S3 and still trains the visible Whisper/BOS path. Prediction first
samples real discrete S3 tokens without gradients, then re-encodes them with
autograd/training dropout for FM. No gradient is claimed through argmax or
the untied S3 output classifier. Frozen S3/Whisper weights stay frozen; their
trainable layer mix/projector and the S3 input embeddings receive FM gradients.

Current prefix YAMLs explicitly enable joint gradients and write new `*_joint`
outputs. Historical configs/checkpoints missing `semantic_fm_grad` resolve to
false for reproduction; implicit changes of this policy on resume are rejected.
Prior runs/checkpoints were preserved. No full 20,000-step run is submitted.

## Environment and parameters

- Image: `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`.
- Partition/node: `pdgpu-sjtu-ai` / `szaic-mlops-npu-0004`, Ascend 910B4.
- Same-path home mount `/aistor/sjtu/hpc_stor01/home/chenguanyu`; CANN sourced;
  4 CPU threads/rank; no manual device visibility setting.
- Initialization: `/aistor/sjtu/hpc_stor01/home/chenguanyu/llm/Qwen3-0.6B-Base`;
  safetensors staged in `/tmp/transfusion_qwen3` with `TRANSFUSION_QWEN_PATH`.
- Semantic LoRA r64/alpha128/dropout .05, acoustic full; BF16 autocast.
- Semantic/acoustic peak LR `5e-5` / `1e-4`, both warmups 1000. First three
  actual LRs `5e-8,1e-7,1.5e-7` / `1e-7,2e-7,3e-7`.
- `pred_condition_prob=.2`, `cond_drop_prob=.2`; smoke forces GT/predicted/drop
  successively. Training/gradient diagnostics: CFG strength not applicable.
- Data index `runs/sense_cfm_data_index/data_clean24k_indexed.yaml`, online
  degradation `configs/sense_cfm_ascend/v2_unified.yaml`.
- Root output: `runs/transfusion_joint_20261007/`.

## Jobs and acceptance

Single-NPU parent `job-179138271017824132854-chenguanyu`, task suffix `-master-0`:
Completed (3 m 37 s), 1 NPU / 8 CPUs / 96G on the fixed node. Ran CPU/NPU pytest followed
by `enhance_transfusion.train --config configs/transfusion/smoke_prefix.yaml
--output-dir runs/transfusion_joint_20261007/single --smoke`.
Batch 1, 2 s audio, 3 updates, then validation and checkpoint verification.
Verified checkpoint `single/model_3.pt`; metrics `single/train_rank0.jsonl`,
device audit `single/devices_rank0.json`, and TensorBoard in `single/tensorboard/`.

Regression result: **51 passed**, 23.61 s, no skips (`tests.xml`). Covers
FM-only nonzero semantic gradients and actual optimizer updates in GT,
predicted and CFG modes, full/LoRA semantics, noisy Mel on/off, checkpointed
forward, predicted gradient independence from GT, CFG gradient isolation from
S3, CPU/NPU gradient parity and BF16 NPU adapters. The split implementation
matches joint block-attention forward and parameter gradients. Historical
checkpoint policy/loading and prior prefix/flow-only/causality tests pass.

Four-NPU parent `job-179138302507078964950-chenguanyu`, one task suffix
`-master-0`, 4 NPUs / 16 CPUs / 384G. Same `smoke_prefix.yaml`, batch 1 per rank
(global 4), 2 s audio. Fresh Qwen -> update 3 -> local staged checkpoint ->
resume update 4. Output `four/`; verified final checkpoint `four/model_4.pt`.
Peak LR/warmup/probabilities match above; update 4 actual LR is `2e-7 / 4e-7`.
No inference CFG. Completed in 7 m 54 s. Scheduler confirmed one task with
4 NPUs on `szaic-mlops-npu-0004`, and logs show all four local ranks on
`npu:0` through `npu:3`. All ranks completed update 3 and reduced validation,
restored update 3, then completed update 4 with finite losses/gradients and
expected independent learning rates. `TF_ACCEPT_TRAIN` passed at both saved
updates. Per-rank JSONL logs, device audits, resolved config, latest pointer
and TensorBoard are in `four/`. Startup/first-update costs are not used as
steady-state speed measurements.

Gradient/profile parent `job-179138302517047359235-chenguanyu`, one task suffix
`-master-0`, 1 NPU / 8 CPUs / 96G on the same node. Sequential stages:

1. `scripts/verify_transfusion_joint_gradients.py --output-dir
   runs/transfusion_joint_20261007/gradients`: real Qwen/Whisper/S3 weights,
   LibriTTS-R 2 s fixture / batch 1, NTP weight 0, FM weight 1. Checks all
   three modes with noisy Mel on/off; six backward passes and **zero optimizer
   updates**. LR and warmup therefore not applied. S3 output classifier's FM
   gradient must be zero; frozen encoders must have no gradients. Results and
   exact fixture source go to `gradients/joint_gradients.json`.
2. Profile current `qwen3_06b_prefix.yaml`: 10 s / batch 2 / GT, 3 warmups + 5
   measured updates, plus two separate trace passes. Output `profile_10s/`.
3. Same config: 2 s / batch 1 / GT and predicted separately, each 2 warmups + 3
   measured updates. Output `profile_2s/`.

Profiles initialize from Qwen, use peak LR `5e-5 / 1e-4`, 1000 warmups and
BF16, with no trained checkpoint. Config probabilities remain .2/.2 but modes
are forced, so GT/predicted profiles have actual CFG dropout zero. CFG strength
is not applicable. Outputs include `timing_rank0.jsonl`, `summary_rank0.json`
and exact fixture sources. Completed in 6 m 11 s; all six gradient cases and
all three profile cases passed with finite loss/gradients.

## Real-weight FM-only gradient results

All six cases passed on NPU, with `ntp_weight=0`. The following are raw,
unclipped gradient L2 norms, not quality or convergence scores. K/V columns
refer to layer 0 semantic LoRA projections; projector is the trainable
Whisper-to-Qwen projection. Every audited gradient was finite and on NPU.

| Noisy Mel | Condition | Semantic K | Semantic V | Whisper layer mix | Whisper projector |
| --- | --- | ---: | ---: | ---: | ---: |
| on | GT | 26.9223 | 33.5553 | 0.7879 | 505.7371 |
| on | predicted | 20.5485 | 26.6010 | 0.9067 | 397.9624 |
| on | CFG drop | 29.7171 | 32.1743 | 0.4730 | 520.5173 |
| off | GT | 18.7898 | 26.5790 | 1.1377 | 391.6503 |
| off | predicted | 36.3390 | 46.4471 | 1.4801 | 691.3634 |
| off | CFG drop | 38.9855 | 46.8077 | 1.0840 | 744.0751 |

Both predicted cases generated 128 actual S3 tokens, then used a differentiable
replay. S3 embedding, acoustic K and Mel projection also received nonzero FM
gradients in every case. In CFG cases only the BOS embedding is visible; all
S3 code embedding gradients are exactly zero. The untied S3 classifier's
gradient is zero with NTP disabled. Frozen Whisper/S3 parameters have no
gradients. Full values and source audio paths are in
`runs/transfusion_joint_20261007/gradients/joint_gradients.json`.

## Updated timing and placement

These are measurements of the corrected joint-gradient path, including
frontend, full NTP + FM backward and optimizer. Warmups are excluded. Predicted
mode includes real AR generation **and** differentiable semantic replay.

| Seconds | Batch | Condition | Measured updates | Mean s/update | P50 s/update | Peak allocated GiB |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 10 | 2 | GT | 5 | 1.397 | 1.313 | 12.23 |
| 2 | 1 | GT | 3 | 1.480 | 1.299 | 11.18 |
| 2 | 1 | predicted | 3 | 9.394 | 9.371 | 11.19 |

All are short acceptance probes; other smoke processes shared the node's host
resources. Do not infer convergence, quality or population-level mixed-mode
speed from them. Predicted mode remains dominated by sequential generation;
aggregate AR throughput was 18.24 tokens/s in the 2 s/batch 1 case.
No full 10 s predicted sweep was repeated for this correction.

Runtime hooks report NPU BF16 semantic/acoustic inputs and NPU FP32 Whisper
inputs. S3, trainable projections and trainable gradients pass NPU audits;
only necessary spectral DSP remains CPU. Profile trace:
`profile_10s/trace_rank0/job-179138302517047359235-chenguanyu-master-0_635_20261007142647661_ascend_pt/ASCEND_PROFILER_OUTPUT/`
under the output root. `kernel_details.csv` contains 16,928 NPU kernels,
including FlashAttention/FlashAttentionGrad, MatMul, RMSNorm and RMSNormGrad.
This is device execution evidence, not a claim of peak FLOP utilization.

All three VC jobs completed. These checks validate the corrected training
objective, gradient routing, device placement and persistence; no enhancement
quality claim or long training run follows from the smoke checkpoints. Audio
inference was not rerun for this training-graph-only correction; checkpoint
export/load and no-grad sampling remain covered by regression tests.
