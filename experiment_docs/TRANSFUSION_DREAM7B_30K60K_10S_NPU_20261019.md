# Dream Transfusion 30k/60k Ascend 8-NPU run

> 2026-11-30归档说明：Dream Transfusion专属配置已按用户要求删除，本文保留历史实验参数和结果，旧启动命令不再作为当前入口。见[本次清理记录](inventory_20261130/CLEANUP.md)。

> 2026-11-06 定性补充：本实验是**冻结语义支路、仅训练声学分支的可用初始化起点**。
> 尽管使用 Dream 逐层 K/V，它没有 S3/DLM 优化，也没有 FM 到语义支路的反传，
> 不能作为本项目所指的联合 Transfusion 结果。90k 权重用于后续
> [S3 + flow 联合训练](TRANSFUSION_JOINT_FROM90K_20K40K_20261106.md)。

> 2026-11-06 清理补充：下文独立测速/audit/trace 临时目录已按用户要求删除；
> 正式 90k 训练目录及 checkpoint 保留。历史测量统计及必要 JSON 汇总见
> [清理记录](SMOKE_CLEANUP_20261106.md)。

## Production selection

The run uses the acoustic-only Dream DLM-latent path.  The frozen Dream/TIMUSE
semantic branch is retained as the FM condition and the 28-layer acoustic branch
is trainable.  The selected Ascend path is `varlen_attention=true`,
`a800_fast_path=false`, `gradient_checkpointing=true`, and
`data.spectral_device=npu`.  The A800 custom packing switch was slower on the
same Ascend 910B4 fixture (9.25 s/step versus 9.10 s/step).

The data path is the unified `frame_pairs`/`dynamic_frames` sampler from
`configs/data/emilia_ovrl340_noise_full.yaml`, using the indexed clean corpus
`runs/transfusion_clean_durations_emilia_full_20261018/index.json`.  Every row
is cropped to at most 10.0 seconds and batches are formed by the dynamic frame
budget.  Dream's 64 GiB per-NPU memory budget uses `frames_per_rank=38400`
(about 40 ten-second rows at the measured shape); the sampler and 10-second
cap are otherwise the same pipeline used by the unified recipes.

## FlashAttention and device audit

Environment: image
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`,
container `495519a6f877`, node `szaic-hpc-debug-0003`, CANN 8.2.RC1,
PyTorch/torch_npu 2.6, eight NPUs.

The installed CANN `torch_npu.npu_fusion_attention` documentation was checked
before the final trace.  It supports `BNSD`, `BSND`, and `TND`; TND requires
the cumulative `actual_seq_qlen` and `actual_seq_kvlen` arrays.  The code passes
those arrays for packed attention, uses `sparse_mode=2` with the cached
left-up causal mask, and keeps BF16 Q/K/V with matching head dimensions.

The formal-path trace is in
`runs/transfusion_dream7b_fast10s_current_local8_baseline_npu_trace_20261019/trace_rank0/`.
Its `operator_details.csv` contains:

| CANN operator | calls |
| --- | ---: |
| `npu::npu_fusion_attention` | 144 |
| `aclnnFlashAttentionScore` | 60 |
| `aclnnFlashAttentionVarLenScore` | 56 |
| `npu::npu_fusion_attention_grad` | 28 |
| `aclnnFlashAttentionUnpaddingScoreGrad` | 28 |

The baseline trace was run with `TRANSFUSION_NPU_FUSED=1`,
`TRANSFUSION_VARLEN_ATTENTION=1`, `TRANSFUSION_NATIVE_GQA=1`, and
`TRANSFUSION_FUSED_ROPE=1`.  `devices_baseline_npu_rank0.json` and the dynamic
benchmark's `devices_rank0.json` show NPU placement for spectral DSP, Whisper,
S3, Dream semantic input, acoustic input, and all model branches.  CPU is used
only for file reading, sampler metadata, and host-side cumulative sequence
lengths; no model or DSP branch falls back to CPU.

## Timing evidence

The matched fixed-shape 8-NPU comparison uses 40 rows of 10 seconds (400 audio
seconds per update), BF16, no accumulation.  The stable mean across eight ranks
is:

| path | frontend | Dream DLM | FM forward | backward | total |
| --- | ---: | ---: | ---: | ---: | ---: |
| NPU DSP + `a800_fast_path=false` | 0.19 s | 3.41 s | 1.21 s | 3.97 s | **9.10 s** |
| NPU DSP + `a800_fast_path=true` | 0.19 s | 3.29 s | 1.22 s | 4.22 s | **9.25 s** |

The true dynamic sampler benchmark is in
`runs/transfusion_dream7b_dynamic10s_bench_local8_20261019/`.  After the first
worker/compile step (20--28 s), updates 2--3 ran at 9.50--10.23 s per rank,
with `data_s` at 0--0.18 s, `frontend_enqueue_s` at 0.10--0.25 s, and maximum
Mel lengths of 938 frames (the 10-second cap).  No update exceeded the cap or
entered an internal microbatch split.

## Formal curriculum

Production configs:

- `configs/transfusion/dream7b_dlm_latent_timuse_lora_acoustic_only_10s_npu_production_stage1.yaml`
- `configs/transfusion/dream7b_dlm_latent_timuse_lora_acoustic_only_10s_npu_production_stage2.yaml`

Stage 1 uses semantic/acoustic LR `5e-5/1e-4`, warmup `2000/2000`,
`cond_drop_prob=0.2`, `pred_condition_prob=0`, and runs updates 0--30,000.
Stage 2 resumes the Stage 1 checkpoint at update 30,000 with LR `1e-5/2e-5`,
warmup `0/0`, the same condition probabilities, and ends at cumulative update
90,000 (60,000 new updates).  `cfg_strength` is not applicable to training.

Output root:
`runs/transfusion_dream7b_30k60k_10s_npu/`.

The formal controller was started inside the container with PID `103032`
(launcher shell PID `103030`) on 2026-10-19.  It uses one single-node
8-process `accelerate launch`, four CPU threads per rank, and explicit fused-op
environment flags.  The live log is
`runs/transfusion_dream7b_30k60k_10s_npu_launch.log`.

At handoff, all eight ranks had emitted `TF_SETUP` and `TF_DATA_READY`; Stage 1
was running normally through update 4 at roughly 10.0--10.3 s/step after the
initial compile/data warmup.  No fallback, traceback, or OOM message was
present in the live log.
