# Native Audio DLM-CFM pipeline probe

> 2026-11-30归档说明：本文引用的闲置smoke/debug/性能测试原输出已清理，小型配置和日志摘要保留。见[本次清理记录](inventory_20261130/CLEANUP.md)。

## Purpose

Test whether the semantic DLM forward for microbatch `i+1` can overlap with
the CFM forward/backward for microbatch `i` on one local 8-NPU Docker job,
while keeping a single immutable parameter snapshot for both microbatches.

The probe uses a window of two microbatches and performs one optimizer update
after both backward passes. This is required because `semantic_fm_grad=true`:
updating after the first microbatch would invalidate the parameter version
captured by the second semantic graph.

## Configuration and data amount

- Replacement config: `configs/transfusion/native_latent_cfm_joint_20k40k_stage1.yaml`
- Stage plan: `20k_40k`, stage 1
- Semantic architecture: Native Audio DLM, `dlm_latent` CFM conditioning
- Semantic and acoustic learning rates: `1e-4`
- Warmup: `5000` updates for both branches
- `cond_drop_prob`: `0.2`
- One microbatch: the same `frame_pairs + dynamic_frames` sampler unit used by
  the formal trainer and VC jobs: `frames_per_rank=76800`, at most 128 samples,
  maximum 10 seconds per recording, world size 8.
- One pipeline window: two such microbatches, so it consumes approximately two
  formal batches before one optimizer update.

The run used the local Docker image
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`,
all eight local NPUs, and `--ipc=host` because the default Docker shared memory
caused DataLoader worker bus errors before the model was executed.

## Results

The timing starts after the two frontend batches have been prepared, so it
measures semantic/CFM compute and update synchronization. The serial probe
uses the same two microbatches and the same delayed optimizer update.

| mode | window 1 | window 2 | effective time per microbatch (window 2) |
|---|---:|---:|---:|
| stream pipeline | 13.20 s | 9.31 s | 4.65 s |
| serial, same window | 12.09 s | 9.15 s | 4.58 s |

The pipeline and serial losses match to the displayed precision. For example,
window 2 has `(loss0, loss1) = (40.4941, 42.4872)` in both runs; gradient norms
are `30.719692` and `30.719755`, respectively. All values are finite, and all
eight ranks completed the manual gradient reduction and optimizer update.

## Conclusion

The windowed implementation is correct: semantic graphs can be prepared on a
second NPU stream, CFM can consume the first graph, and gradients can be
accumulated before one optimizer update. It does not speed up this model on
the tested Ascend 910B4 setup. The two large model stages contend for the same
NPU compute resources, so stream/event overhead slightly outweighs any overlap.
The formal VC `step_s` also includes data loading and frontend work; therefore
the 4.6-second figure must not be compared directly with its roughly
8.2–8.8-second end-to-end step. The current result does not justify replacing
the production trainer with this pipeline mode.

## Memory and larger-batch follow-up

The formal single-batch trainer reports about 17.96 GiB allocated and 21.06
GiB reserved per 64 GiB 910B4 card. This headroom cannot be spent directly on
an uncheckpointed two-stream window: disabling gradient checkpointing caused
an OOM at roughly 58.8--59.1 GiB even with the original `frames_per_rank=76800`,
because both semantic graphs remain live while the first flow graph runs.

Keeping checkpointing enabled and increasing `frames_per_rank` to 96000 did
fit, with a peak of 41.17 GiB allocated and 55.50 GiB reserved, but the steady
second window took 20.06 s versus 9.31 s at 76800. Increasing to 153600 while
also disabling checkpointing reached about 58.8 GiB and failed before the
first semantic window completed. The extra HBM therefore does not translate
into better throughput by simply enlarging this dynamic batch.

## NPU timeline follow-up

The probe was rerun with `--trace-dir` in the same Ascend Docker image and on
all eight local 910B4 devices. The trace is under
`runs/native_audio_dlm_cfm_pipeline_profiler_20261116/rank0/` (the other rank
traces are retained beside it). The profiler was enabled only for window 2;
therefore its 142.8 s wall time includes profiler overhead and must not be used
as a throughput measurement.

The parsed `step_trace_time.csv` reports 7.512 s of device Computing, 2.552 s
of Free time, 0.180 s of communication, and 0 s of reported communication
overlap over a 10.244 s device window. The largest kernel groups are
FlashAttention backward (1.172 s), MatMul (1.151 s), FlashAttention forward
(0.977 s), and another MatMul group (0.873 s). This confirms that the stages
are dominated by dense attention and matrix kernels, but they do not occupy the
AICore continuously. The trace also contains the two physical stream/event
paths used by the probe and frequent `EVENT_WAIT` records, so the idle time is
currently dependency/launch gaps rather than spare HBM capacity that a larger
allocation would automatically use.

The practical implication is that a same-device stream pipeline is not yet the
right optimization boundary. The next useful experiments are static-shape
bucket plus graph capture, reducing host launch/event gaps, and fusing the
remaining RoPE/SwiGLU pointwise and projection work. Splitting semantic and
CFM onto different NPU subsets is the option that can provide true compute
overlap, but it requires an explicit cross-group activation/gradient schedule.

## 2026-11-17 kernel and varlen follow-up

The local 8-NPU probe was repeated with the CANN `npu_rotary_mul` native-RoPE
path and the backward-capable `npu_swiglu` kernel. The latter combines the
gate/up projection GEMM and SwiGLU activation path. A one-card equivalent MLP
test produced zero forward, input-gradient, and weight-gradient difference
from the reference path. In the full probe, the steady window-2 time was:

| path | window 2 | peak allocated |
|---|---:|---:|
| fused RoPE, reference SwiGLU, TND varlen | 8.984 s | 22.57 GiB |
| fused RoPE + fused SwiGLU, TND varlen | 8.765 s | 22.15 GiB |
| fused RoPE + fused SwiGLU, regular padded attention | **8.430 s** | 22.45 GiB |

The regular padded path deliberately sets `model.varlen_attention: false` in
the Native 162M configs. Although it computes padded positions, it avoids the
TND packing path's host scalar synchronization and index/scatter work for the
fixed 10-second buckets. The paired profiler traces show:

| path | device Computing | Free | `EVENT_WAIT` duration (nested) | host `aten::item` duration |
|---|---:|---:|---:|---:|
| fused SwiGLU + TND varlen | 6.991 s | 2.422 s | 12.257 s | 1.385 s |
| fused SwiGLU + regular attention | 6.749 s | 2.674 s | 11.882 s | 0.805 s |

The no-varlen path removes the repeated `bool(key_valid.all())` and
length-list synchronizations (`aten::is_nonzero` falls from about 610 ms to
4 ms) and reduces the end-to-end stage despite its larger attention tensors.
The trace still shows roughly 2.7 s of Free time, so this is a kernel/host-gap
reduction rather than proof that the stream pipeline is compute-saturated. The
pipeline-versus-serial difference remains below measurement noise; the
same-device branches still contend for AICore. `TRANSFUSION_NPU_FUSED_SWIGLU=0`
and `model.varlen_attention: true` remain explicit rollback switches for older
CANN builds or workloads with unusually high padding ratios.

## 2026-11-17 bucketed-DDP trace

The probe was rerun after replacing the per-parameter manual all-reduce with
DDP's bucketed gradient synchronization. The run used the same local Docker
image, eight 910B4 NPUs, `window=2`, and the regular padded attention path.
The measured update was `128.681 s` because CANN profiling was enabled; this
wall time is profiler overhead and is not a throughput number. Without the
profiler, the corresponding steady updates were `7.745 s` and `7.433 s` for
the stream pipeline, versus `7.762 s` and `7.470 s` for the serial probe.

Across the eight rank traces, the device timeline averaged `6.229 s` of
Computing, `2.576 s` of total communication (partly overlapped), and `1.527 s`
of Free time per profiled stage; the slowest rank's stage was `8.945 s`.
The losses and gradient norm matched the serial probe to floating-point
roundoff. Thus bucketed DDP removes the probe's artificial small HCCL launch
overhead, but same-device stream overlap still gives only about 0.5% and does
not make the AICore timeline compute-saturated.

## 2026-11-17 device-only semantic mask

The profiler exposed a larger host-side hole outside the model layers. The
original `sample_token_mask` loop called `lengths[index].item()` and performed
row-by-row `index_put` while constructing every Native masked-DLM target. On a
representative `B=58, L=500` NPU mask, that took `0.243 s`; the vectorized
device-only sampler takes `0.0010 s` and preserves per-row valid positions and
the exact mask count. CPU/reference behavior remains available through
`TRANSFUSION_FAST_MASK=0`.

The real eight-NPU A/B used identical data and model settings. With the old
sampler, steady window-1 updates took `4.558 s` and `4.693 s`; with the NPU
sampler they took `3.427 s` and `3.555 s`, a `24--25%` reduction. Losses and
gradient norms remained finite, and peak HBM stayed around `17.8 GiB`.

The fast-mask trace confirms the cause: rank-averaged device Computing was
`3.171 s`, Free time `0.218 s`, and device Stage `3.525 s`. The old trace had
about `3.72 s` of host `aten::_index_put_impl_` and `0.78 s` of
`aten::_local_scalar_dense`; the fast trace has no large `index_put` entry and
only `0.008 s` of local-scalar host time. The remaining stage is now mostly
FlashAttention/MatMul and HCCL rather than mask construction.

With the fast sampler, accumulating two microbatches reduces the steady
window time from `3.43--3.55 s` per microbatch at `window=1` to
`6.50--6.51 s` per two-microbatch update (`3.25 s` per microbatch). The
serial and stream implementations are again indistinguishable at this
resolution (`6.511 s` versus `6.514 s`), so accumulation gives a modest
HCCL-amortization benefit but same-device stream overlap gives no extra
throughput. The two-microbatch run peaked at about `21.9 GiB` allocated and
remained finite.

## Graph-capture compatibility check

`torch.npu.make_graphed_callables` was tested on the fixed-shape semantic and
CFM blocks. CANN 8.2.RC1 rejects capture at `capture_end` with
`capture model contains a stream that was not joined to the original stream`.
The same error occurs for both `torch_npu.npu_fusion_attention` and the
fallback `scaled_dot_product_attention`; a simple Linear/MatMul graph captures
correctly. Therefore graph replay cannot currently wrap the production
FlashAttention path on this image. It remains a future option after a CANN
runtime update or a compatible attention kernel, and is not enabled in the
trainer.
