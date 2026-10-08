# Qwen3 Transfusion implementation and Ascend acceptance

Historical result: the gradient-isolation design tested here was subsequently
corrected to allow FM to train the semantic branch, as requested. See
[joint-gradient acceptance](TRANSFUSION_JOINT_ASCEND_20261007.md). Retain these
measurements as records of the original detached configuration only.

Date: 2026-10-07. This record concerns implementation validation, not a trained
speech-quality result. Model: independent Qwen3-0.6B-Base semantic/acoustic
Transformer branches; semantic LoRA r64/alpha128, acoustic full fine-tuning.

Acceptance complete: 24 tests passed, single-NPU and final-code four-NPU
training/resume passed, exported-model audio inference passed, and all 2/5/10 s
timing cases completed. Neural modules and gradients are on NPU; spectral DSP
is on CPU. Final 10 s/batch 2 predicted-mode median is 34.341 s/update, versus
80.641 s before the incremental-attention/AR-dtype fixes. GT median is 1.937 s.
This is implementation validation; no full 20000-update training was launched.

## Fixed settings

- Initialization: `/aistor/sjtu/hpc_stor01/home/chenguanyu/llm/Qwen3-0.6B-Base`;
  new S3 and Mel interfaces are randomly initialized.
- Reference config: `../configs/transfusion/qwen3_06b.yaml`.
- Semantic/acoustic peak LR: `5e-5 / 1e-4`; warmup `1000 / 1000` updates.
- Condition selection: GT/prediction/drop `0.6 / 0.2 / 0.2`, mutually exclusive
  per sample. Prediction is free-running AR. CFG drop hides S3 while retaining
  Whisper prefix and noisy Mel. FM gradients are detached from semantic K/V.
- Training data: existing indexed clean24k training sources and V2 unified
  degradation, not URGENT evaluation data. CPU threads: 4 per NPU rank.
- Image: `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`.
- Home volume mounted at its original absolute path; CANN environment sourced.

## Jobs

All jobs use partition `pdgpu-sjtu-ai`, the image above, one task named
`<parent-job>-master-0`, and the same-path home mount from `AGENTS.md`.
Single-NPU model jobs allocate 8 CPUs / 96 GiB host RAM; four-NPU jobs allocate
16 CPUs / 384 GiB. The two operator-only probes allocate 4 CPUs / 32 GiB and
have no training LR, scheduler warmup, condition dropout or CFG setting.
Model jobs stage Qwen safetensors under `/tmp/transfusion_qwen3` and set
`TRANSFUSION_QWEN_PATH`; distributed resume stages the checkpoint under `/tmp`
and sets `TRANSFUSION_RESUME_CHECKPOINT`. CANN is sourced and OMP/MKL/OpenBLAS
thread counts are 4. No physical device IDs or cross-node tasks are used.

| Parent job | Purpose | Node / NPUs | Batch / updates | Output | Status |
| --- | --- | --- | --- | --- | --- |
| `job-179133793810497112538-chenguanyu` | Unit tests, then real-weight three-mode smoke | `szaic-mlops-npu-0004` / 1 | 1 / 3, max 2 s | `runs/transfusion_smoke_20261007_1npu` | 13 tests passed; audit falsely compared `npu` with `npu:0`; fixed |
| `job-179133831430343512911-chenguanyu` | Repeat three-mode smoke after device audit correction | `szaic-mlops-npu-0004` / 1 | 1 / 3, max 2 s | `runs/transfusion_smoke_20261007_1npu_v2` | CANN FlashAttention rejected broadcast query-axis mask; now materialized once per acoustic forward |
| `job-179133845823471427597-chenguanyu` | CPU/NPU tests and corrected FlashAttention smoke | `szaic-mlops-npu-0004` / 1 | 1 / 3, max 2 s | `runs/transfusion_smoke_20261007_1npu_v3` | 19 tests passed; all modes completed, finite loss/gradients; `model_3.pt` saved |
| `job-179133867303237881385-chenguanyu` | Four local ranks, spawned data workers, validation, checkpoint/resume | `szaic-mlops-npu-0004` / 4 | 1 per rank / 3 then 4 | `runs/transfusion_smoke_20261007_4npu{,_resume}` | Stopped disposable smoke after worker `ModuleNotFoundError: sense`; added spawn-safe wrappers |
| `job-179133867304198450574-chenguanyu` | Synchronized baseline profiling and operator trace | `szaic-mlops-npu-0004` / 1 | 1 / 24, 2 s | `runs/transfusion_profile_20261007_baseline` | Complete; GT/predicted/drop p50 1.621/16.384/1.479 s |
| `job-179133869556422582192-chenguanyu` | Single-rank resume, inference export, short/chunk-boundary waveform inference | `szaic-mlops-npu-0004` / 1 | 1 / resume 3 → 4 | `runs/transfusion_acceptance_20261007` | Complete; resume + export + 2 audio files/3 chunks accepted |
| `job-179133891499720641039-chenguanyu` | Repeat four-rank training/validation/resume with worker import fix | `szaic-mlops-npu-0004` / 4 | 1 per rank / 3 then 4 | `runs/transfusion_smoke_20261007_4npu_v2{,_resume}` | Complete; all 4 ranks trained, validated and resumed to update 4 |
| `job-179133891500221692412-chenguanyu` | Optimized numerical tests and 2 s performance matrix | `szaic-mlops-npu-0004` / 1 | 1 and 2 / 104 profile updates | `runs/transfusion_profile_20261007_2s` | Complete; all 8 cases have 10 measured updates |
| `job-179133906265970634765-chenguanyu` | 5 s performance matrix | `szaic-mlops-npu-0004` / 1 | 1 and 2 / 104 profile updates | `runs/transfusion_profile_20261007_5s` | Complete; all 8 cases have 10 measured updates |
| `job-179133906381761624091-chenguanyu` | 10 s performance matrix | `szaic-mlops-npu-0004` / 1 | 1 and 2 / 104 profile updates | `runs/transfusion_profile_20261007_10s` | Complete; all 8 cases have 10 measured updates |
| `job-179133942721077446861-chenguanyu` | Final tests including nonzero BF16 LoRA merge; full frontend/forward/backward NPU trace | `szaic-mlops-npu-0004` / 1 | 1 / 2 GT updates + 2 trace forward/backward passes | `runs/transfusion_final_validation_20261007` | Complete; 21 tests passed; complete NPU operator trace parsed |
| `job-179133976197636050376-chenguanyu` | Larger-batch GT capacity/throughput probe and trace | `szaic-mlops-npu-0004` / 1 | 8 / 6 updates + 2 trace passes, 10 s | `runs/transfusion_profile_20261007_b8` | Complete; 1.793 s GT p50, 12.85 GiB peak; default batch remains 2 |
| `job-179134028826449864814-chenguanyu` | Incremental attention operator API/numerical probe | `szaic-mlops-npu-0004` / 1 | Operator only; no optimizer/checkpoint | `runs/transfusion_decode_probe_20261007` | API probe found this torch_npu version expects Tensor K/V, not Tensor lists; adjusted probe |
| `job-179134037606527007996-chenguanyu` | Corrected incremental attention numerical/latency probe | `szaic-mlops-npu-0004` / 1 | Batch 1/2, KV 512/1024/1109; no optimizer | `runs/transfusion_decode_probe_20261007_v2` | Complete; masked/strided BF16 max error <0.001, incremental kernel faster |
| `job-179134066153223384035-chenguanyu` | Incremental-kernel tests, 2 s AR profiling, repeated exported-model inference | `szaic-mlops-npu-0004` / 1 | 1 and 2 / 12 profile updates | `runs/transfusion_decode_profile_20261007_2s`, `runs/transfusion_acceptance_20261007/audio_incremental` | 24 tests and profile completed; task stopped before completing inference to align cached AR residual dtype with prefill |
| `job-179134066155927446619-chenguanyu` | Incremental-kernel 5 s AR profiling | `szaic-mlops-npu-0004` / 1 | 1 and 2 / 12 profile updates | `runs/transfusion_decode_profile_20261007_5s` | Stopped disposable probe for AR dtype alignment; partial timings retained |
| `job-179134066256076286816-chenguanyu` | Incremental-kernel 10 s AR profiling | `szaic-mlops-npu-0004` / 1 | 1 and 2 / 12 profile updates | `runs/transfusion_decode_profile_20261007_10s` | Stopped disposable probe for AR dtype alignment; partial timings retained |
| `job-179134108483473396314-chenguanyu` | Final 2 s prediction/mixed profiling, dtype/cache tests and exported-model inference | `szaic-mlops-npu-0004` / 1 | 1 and 2 / 52 profile updates | `runs/transfusion_final_profile_20261007_2s`, `runs/transfusion_acceptance_20261007/audio_bf16` | Complete; 24 tests passed, all cases measured, both audio files accepted |
| `job-179134108485798235199-chenguanyu` | Final 5 s prediction/mixed profiling | `szaic-mlops-npu-0004` / 1 | 1 and 2 / 52 profile updates | `runs/transfusion_final_profile_20261007_5s` | Complete; all 4 affected cases have 10 measured updates |
| `job-179134108525555595790-chenguanyu` | Final 10 s prediction/mixed profiling | `szaic-mlops-npu-0004` / 1 | 1 and 2 / 52 profile updates | `runs/transfusion_final_profile_20261007_10s` | Complete; all 4 affected cases have 10 measured updates |
| `job-179134129915808873339-chenguanyu` | Final-code four-rank resume, all modes, validation and checkpoint | `szaic-mlops-npu-0004` / 4 | 1 per rank / resume 4 → 7, max 2 s | `runs/transfusion_smoke_20261007_final_4npu` | Complete; all four ranks reached update 7, validation and checkpoint accepted |

Smoke forces GT/predicted/drop in turn to guarantee coverage. The training CFG
strength is not applicable. The reference inference setting is Euler 8 steps,
`cfg_strength=0.5`; final inference validation is recorded below.

All acceptance jobs have finished or were explicitly stopped as recorded. Logs are available
using `vc logs --task <parent-job>-master-0`; runtime and per-rank training logs
are persisted in each output directory.

## Functional acceptance

- Single NPU checkpoint: `runs/transfusion_smoke_20261007_1npu_v3/model_3.pt`.
  Resume output: `runs/transfusion_acceptance_20261007/resume/model_4.pt`.
  Actual resumed semantic/acoustic LR: `2e-7 / 4e-7` (warmup update 4).
- Four NPU checkpoints: `runs/transfusion_smoke_20261007_4npu_v2/model_3.pt`
  and `runs/transfusion_smoke_20261007_4npu_v2_resume/model_4.pt`.
  Config: `../configs/transfusion/smoke_4npu.yaml`, batch 1 per NPU, global batch 4,
  2 spawned CPU workers per rank. All ranks share the single node/task above.
  Validation reported finite NTP/FM losses separately for GT, prediction, drop.
  Steady forced-mixed updates 2–3 took approximately 9.7–10.4 seconds per rank;
  ranks without AR wait for a rank that generates 128 tokens. The first update
  after process restart includes worker startup and compilation (~79 seconds)
  and is not a steady training-speed measurement.
- The final incremental-attention/dtype implementation also passed four-rank
  resume 4 → 7, all condition modes, validation, finite-gradient checks and
  saving: `runs/transfusion_smoke_20261007_final_4npu/model_7.pt` (plus an
  intermediate `model_6.pt`). Update 7 semantic/acoustic LR: `3.5e-7 / 7e-7`.
- Export: `runs/transfusion_acceptance_20261007/inference.pt`, no optimizer.
  Inputs: `runs/transfusion_acceptance_20261007/inputs/{short,boundary}.wav`;
  source training recordings and fixed 10 dB Gaussian degradation are recorded
  in `inputs/sources.json`. These are not URGENT evaluation samples.
  Outputs: `runs/transfusion_acceptance_20261007/audio/`, 24 kHz PCM24, exactly
  48000 and 241200 samples, all finite. The 10.05 s input exercised two overlapping
  chunks. Manifest: `audio/manifest.jsonl`; configuration/device audit:
  `audio/summary.json`. Euler 8, CFG 0.5 explicitly overridden on the CLI.
- Actual inference inputs to Whisper, semantic Qwen, acoustic Qwen, and BigVGAN
  were all `npu:0`. Whisper/vocoder inputs are FP32, attention/matmul use BF16
  autocast in the two Qwen branches. S3 target encoder inputs/outputs and weights
  are NPU in training. Only spectral DSP stays on CPU. Every trainable parameter
  is checked for finite NPU gradients in the current audit.
- This checks execution, not perceptual enhancement quality. New S3/Mel
  interfaces have only a few updates; all inference examples reached the AR
  duration cap (128 tokens for 2 s, 608 for 10 s). No 20000-update run was started.
- Final-code waveform outputs are in `runs/transfusion_acceptance_20261007/audio_bf16/`,
  with the same export, inputs, seeds, Euler steps and CFG settings. Both files
  again pass length/finite-value checks. `audio_bf16/summary.json` confirms actual
  semantic/acoustic inputs are BF16 on NPU, while Whisper/vocoder inputs are FP32
  on NPU. First BigVGAN invocation has ~33 s cold-start latency; subsequent
  1.05 s and 2 s chunks take ~0.201 s and ~0.340 s for the vocoder, respectively.

## Profiling protocol

Reference config: `../configs/transfusion/qwen3_06b.yaml`, Qwen base initialization,
BF16 autocast, FP32 trainable weights, checkpointing enabled, 4 CPU threads.
Each optimized case uses 3 warmups + 10 measured optimizer updates; durations
2/5/10 seconds, batch 1/2, modes GT/predicted/drop/mixed. Fixed real LibriTTS-R
training excerpts receive 10 dB Gaussian noise; exact filenames are in each
`summary_rank0.json`. I/O/online degradation are excluded from these fixture
timings; CPU resampling/spectral DSP, transfers, frozen encoders, both trainable
branches, backward, and optimizer are included. Timers synchronize the NPU.
Weights update throughout profiling, so this is not a speech-quality comparison.
`timing_rank0.jsonl` includes warmups as negative iteration numbers.

Baseline used 3 warmups + 3 measurements per case at 2 s/batch 1. Optimization
shares RoPE factors, fuses NPU RMSNorm, and temporarily merges LoRA only during
no-grad generation. Both branches remain independently trainable. AR KV cache
and semantic-to-acoustic detachment are unchanged. Temporary merged BF16
weights can have normal rounding differences; weights are rebuilt each call.

Mixed-mode performance depends on the sampled modes: report mean throughput as
total audio seconds / total elapsed seconds, alongside latency percentiles.
The small number of cases cannot establish a population-level mixed-mode rate.

## Measured results

Seconds per optimizer update (P50), excluding warmup. GT and drop include the
full NTP + FM forward/backward and optimizer; predicted adds real cached AR.
This first matrix uses generic SDPA for AR decoding. The subsequent incremental
attention comparison is recorded separately; GT/drop training paths are unchanged.

| Audio seconds | Batch / NPU | GT | Predicted | Drop | Mixed | Peak allocated GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 1.240 | 9.096 | 1.458 | 1.498 | 11.18 |
| 2 | 2 | 1.366 | 9.437 | 1.521 | 1.403 | 11.21 |
| 5 | 1 | 1.747 | 19.512 | 1.259 | 1.554 | 11.26 |
| 5 | 2 | 1.270 | 21.304 | 1.402 | 1.346 | 11.34 |
| 10 | 1 | 1.578 | 39.980 | 1.495 | 1.578 | 11.33 |
| 10 | 2 | 1.937 | 80.641 | 1.759 | 1.767 | 11.50 |
| 10 | 8 | 1.793 | Not measured | Not measured | Not measured | 12.85 |

At 2 s/batch 1, predicted-mode median improves from 16.384 to 9.096 s/update
(1.80x); AR throughput improves from 8.65 to 16.72 tokens/s. At batch 2,
2 s predicted-mode throughput is 30.40 tokens/s across both utterances. This
remains sequential AR generation, not teacher-forced token selection.

The 10 s/batch 8 GT probe processes 80 audio seconds/update, with mean throughput
41.07 audio seconds/s (3 measured updates). Its mean frontend is 0.359 s,
host-to-device copies 0.0056 s, S3 0.0326 s, Whisper 0.0490 s, NTP 0.258 s,
FM forward 0.311 s, backward 0.766 s, optimizer 0.187 s. The frontend includes
S3, transfers and CPU DSP, so those nested times must not be added twice.
This probe verifies GT capacity and batch scaling; batch 8 mixed/AR throughput
has not been measured and the default batch remains 2.

Operator traces: `runs/transfusion_final_validation_20261007/trace_rank0/` and
`runs/transfusion_profile_20261007_b8/trace_rank0/`, each with
`ASCEND_PROFILER_OUTPUT/{kernel_details.csv,step_trace_time.csv,trace_view.json}`.
They contain NPU MatMul, FlashAttention forward/backward, RMSNorm and
RMSNormGrad kernels. The small 2 s/batch 1 trace has 0.140 s device computing
in a 1.560 s recorded stage (~9%); the 10 s/batch 8 trace has 1.102 s in 1.666 s
(~66%). These are traced kernel-busy fractions, not claims of peak FLOP
utilization. They show the small-batch dispatch cost and useful scaling with
more work per update. No model/encoder CPU fallback was observed.
Some traces warn about incomplete allocator lifetime records; peak-memory
figures above come from independent `torch.npu.max_memory_allocated` measurements.

## Final decoder measurements

The final decoder uses native incremental GQA attention for no-grad single-token
steps and casts each new token embedding to the prefill dtype. Previously,
FP32 trainable embeddings caused cached AR residuals to use FP32 while teacher
forcing/prefill used BF16. Tests now assert BF16 cached inputs and compare the
complete cached K/V against a full-history forward with a padded prefix.
Training parameter storage remains FP32. All 24 final CPU/NPU tests passed.

Affected prediction/mixed cases are repeated with 3 warmups + 10 measured
updates, in `runs/transfusion_final_profile_20261007_{2,5,10}s/`. Unaffected GT
and drop values come from the complete 24-case matrix above.

| Seconds | Batch | Predicted P50 s | Predicted AR tokens/s | Mixed P50 s | Mixed mean audio s/s | Peak allocated GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 8.858 | 17.02 | 1.340 | 0.943 | 11.18 |
| 2 | 2 | 8.675 | 34.88 | 4.968 | 0.788 | 11.21 |
| 5 | 1 | 19.048 | 17.41 | 1.310 | 1.625 | 11.26 |
| 5 | 2 | 18.830 | 35.22 | 9.811 | 1.010 | 11.33 |
| 10 | 1 | 34.999 | 18.11 | 1.440 | 2.158 | 11.32 |
| 10 | 2 | 34.341 | 37.14 | 17.432 | 1.141 | 11.50 |

Mixed-mode samples deliberately use random per-utterance choices; a median
near GT time does not imply AR is cheap. Actual mode fractions and generated
token counts are retained in every timing row. This is especially important
for interpreting only ten sampled updates and distributed straggler costs.

At 10 s/batch 2, the final predicted-mode P50 is 34.341 s/update (37.14 generated
tokens/s across two utterances), versus 80.641 s with generic SDPA and FP32
cached residuals: 2.35x faster. This comparison keeps batch, duration, 608-token
per-utterance caps, BF16 autocast, optimizer settings and training objectives fixed.
The two changes were validated together; the measurement does not attribute
the entire gain to either the attention kernel or dtype alignment alone.
