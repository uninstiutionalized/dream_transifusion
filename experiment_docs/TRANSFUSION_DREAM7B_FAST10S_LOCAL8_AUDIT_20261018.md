# Dream-7B acoustic-only 8-NPU speed audit（2026-10-18/19）

> 2026-11-30归档说明：Dream Transfusion专属配置已按用户要求删除，本文保留历史实验参数和结果，旧启动命令不再作为当前入口。见[本次清理记录](inventory_20261130/CLEANUP.md)。

> 2026-11-06：按用户要求，独立 audit/benchmark 输出、trace 和日志已清理，
> 下文保留历史测量结论。必要的小型 JSON 汇总见[清理记录](SMOKE_CLEANUP_20261106.md)。

## 目的和范围

本次只做单机 8 张 Ascend 910B4 的真实 B40/10 秒前后向与 optimizer 诊断，不写 checkpoint，确认
FlashAttention 路由、DSP 放置以及 10 秒/步的主要瓶颈。镜像为
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`，容器
`495519a6f877`，入口为 `scripts/profile_transfusion_fast_ascend.py`。

训练参数沿用 `configs/transfusion/dream7b_dlm_latent_timuse_lora_acoustic_only_fast10s_stage1.yaml`：
semantic/acoustic LR 为 `5e-5/1e-4`，warmup 为 `2000/2000`，`cond_drop_prob=0.2`，
`pred_condition_prob=0`，训练不适用 `cfg_strength`；单卡诊断 batch 为 40 条、每条 10 秒，
8 个 rank，BF16，gradient accumulation 为 1。

## FlashAttention 是否启用

Profiler 产物在
`runs/transfusion_dream7b_fast10s_audit_local8_20261018/trace_rank0/`。当前 fast_all 真实训练步出现：

| operator | 次数 | device 总时长 |
| --- | ---: | ---: |
| `npu::npu_fusion_attention` | 116 | 1717.11 ms |
| `aclnnFlashAttentionScore` | 60 | 215.31 ms |
| `aclnnFlashAttentionVarLenScore` | 56 | 1501.80 ms |
| `npu::npu_fusion_attention_grad` | 28 | 1377.54 ms |
| `aclnnFlashAttentionUnpaddingScoreGrad` | 28 | 1377.54 ms |

调用形状同时包含 Whisper 的 BNSD、Dream 语义支路的 BNSD，以及声学支路的 TND：
`40,28,1001,128`、`40,20,500,64` 和 `74960,16,128`。因此当前路径确实在使用 CANN
FlashAttentionScore/VarLenScore 及其 backward；没有退回 CPU 或普通 PyTorch attention。
`aten::scaled_dot_product_attention` 在 trace 中只有 64 次、73.41 ms，属于未覆盖的参考/辅助路径，
不是主 attention kernel。

本地 torch_npu 2.6/CANN 8.2 的 `npu_fusion_attention` API 文档也确认：BNSD、TND 均为支持布局，
TND 必须提供 `actual_seq_qlen`/`actual_seq_kvlen`；当前代码正是这样调用的。8.2 文档的
`sparse_mode` 约束需要和 mask/varlen 场景匹配，现有 TND 路径使用 `sparse_mode=2` 的左上因果 mask，
并已通过现有 packed causal parity 测试，暂未改成未经验证的 mode 7/8。

## 四路 A/B 计时

完整对照目录为 `runs/transfusion_dream7b_fast10s_audit_local8_20261018/`，以下是 8 个 rank 的测量行
汇总（每个 case 24 行，2 次 warmup + 3 次 measured）：

| case | spectral DSP | fast path | frontend | DLM | FM forward | backward | total |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| baseline | CPU | false | 1.817 s | 3.370 s | 1.209 s | 3.884 s | 10.616 s |
| fast_ops | CPU | true | 1.787 s | 3.324 s | 1.208 s | 4.056 s | 10.711 s |
| fast_all | NPU | true | 0.189 s | 3.347 s | 1.207 s | 4.034 s | 9.116 s |
| baseline_repeat | CPU | false | 1.881 s | 3.314 s | 1.209 s | 3.930 s | 10.673 s |

`devices_fast_all_rank0.json` 确认 spectral DSP、Whisper、S3、语义和声学输入都在 NPU；
`frontend_parity_rank0.json` 的 Whisper/clean/noisy Mel 最大绝对差分别为
`3.62e-5/1.69e-3/2.02e-3`，帧长完全一致，S3 有 258/20000 个离散码差异。NPU DSP 是这组
实验唯一稳定的明显收益，约减少 1.68 秒/步（约 14%）；只打开 `a800_fast_path` 没有收益，
因为当前 CFG key-drop 已经让默认路径进入 TND，custom packing backward 反而略慢。

## 额外实验

### 关闭 gradient checkpointing

配置 `configs/transfusion/dream7b_dlm_latent_timuse_lora_acoustic_only_fast10s_nocheckpoint_stage1.yaml`，
输出 `runs/transfusion_dream7b_fast10s_audit_local8_nocheckpoint_fixed_20261018/`。固定 40×10 秒
形状后，首个前后向在每张 64 GiB NPU 上已有约 58.6 GiB allocated，继续申请 440 MiB 即 OOM；8 个
rank 全部失败。因此不能通过关闭 checkpoint 换取约 1.2 秒的重算时间，当前 `gradient_checkpointing: true`
必须保留。首次未固定 fixture 的尝试因动态数据首批不满足 B40/10 秒检查，保留在
`runs/transfusion_dream7b_fast10s_audit_local8_nocheckpoint_20261018/`，未作为性能结论。

### Dream 全有效语义 mask 不物化

新增显式开关 `model.dream_skip_full_mask`，在所有语义行有效时不构造 B1SS mask，尝试使用无 mask 的
BNSD FlashAttention。与 mask-off 对照均使用同一轮固定 40×10 秒 shape：

- mask-off：`runs/transfusion_dream7b_fast10s_audit_local8_fixed_baseline_20261019/`，8-rank 平均
  `9.258 s/step`；
- mask-on：`runs/transfusion_dream7b_fast10s_audit_local8_skipmask_20261019/`，8-rank 平均
  `9.298 s/step`。

差异在噪声范围内且方向略慢，未将该开关用于推荐配置；代码保留为显式、默认关闭的后续诊断选项。

## 推荐配置和后续

已新增 `configs/transfusion/dream7b_dlm_latent_timuse_lora_acoustic_only_fast10s_ascend_stage1.yaml`：
它只把 `data.spectral_device` 设为 `npu`，保持 checkpoint、变量长度 attention、`a800_fast_path=true`
和其他训练参数，原 fast10s 配置不覆盖。当前瓶颈已从 CPU DSP 转移到 Dream DLM（约 3.35 s）以及
声学 backward/DDP 梯度同步（约 4.0 s）；继续优化应优先做 HCCL bucket/通信重叠和 Dream 语义计算的
专门 profiling，而不是关闭 checkpoint 或重复尝试普通 attention。
