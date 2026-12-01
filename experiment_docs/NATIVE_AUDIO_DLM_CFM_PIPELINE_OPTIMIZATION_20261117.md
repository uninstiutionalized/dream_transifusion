# Native Audio DLM-CFM pipeline optimization audit

> 2026-11-30归档说明：本文引用的闲置smoke/debug/性能测试原输出已清理，小型配置和日志摘要保留。见[本次清理记录](inventory_20261130/CLEANUP.md)。

本轮目标是用 Ascend 910B4 AICore 时间线判断 DLM-CFM 的真正瓶颈，并把能稳定减少 kernel/host 调度开销的改动落到独立配置。所有计时都是本地单机、多卡 Docker 探针；不写 checkpoint，也不改变已有正式 run。

## 已验证的有效改动

### QKV 单 GEMM

`enhance_joint_cfm.layers.Attention.project` 在三个投影都是普通无 bias `Linear` 时，将 Q/K/V 权重拼成一次 `F.linear`，再 split 成 Q/K/V。LoRA 包装的投影自动走原路径。Ascend 默认启用，旧运行时可用 `TRANSFUSION_NPU_FUSED_QKV=0` 回退。

8 卡 CFM-only、10 秒动态帧桶、`frames_per_rank=76800`、fast semantic mask、25 MB DDP bucket、语义 checkpoint 关闭的对照：

| 路径 | update 2 | update 3 |
| --- | ---: | ---: |
| 原 Q/K/V 投影 | 3.187 s | 3.333 s |
| QKV 单 GEMM | 3.057 s | 3.192 s |

稳定步下降约 4%。第一步 loss 与梯度保持有限，QKV 路径的 loss 差异只在 BF16/算子归约顺序范围内。

### 语义分支关闭 activation checkpoint

语义分支关闭 checkpoint、声学分支保留 checkpoint 后，8 卡 CFM-only 探针峰值约 38.6 GiB；联合 semantic+CFM 探针在 6 卡峰值约 41.7 GiB，均未 OOM。两个语义 microbatch 的窗口测试在约 58.1 GiB allocated 时 OOM，因此不能把窗口扩大后保留两份语义图来做流水线。

这组设置已经合并到唯一的 Native 正式配置
`configs/transfusion/native_latent_cfm_cfm_only_20k40k_stage{1,2}.yaml` 和
`configs/transfusion/native_latent_cfm_joint_20k40k_stage{1,2}.yaml`：
`semantic_gradient_checkpointing=false`、`acoustic_gradient_checkpointing=true`。
对应字段已经接入 `Transfusion`，语义和声学分支分别读取各自开关。

### 去除 DLM 空 mask 的 host scalar 同步

旧的 `dlm()` 通过 Python `bool(empty.any())` 和 `bool((empty & ~valid).any())` 检查每行 mask。旧 trace 中 `aten::is_nonzero`/`aten::_local_scalar_dense` 约 87--97 ms，正好形成一个 host 调度空洞。现在改成设备端布尔 first-token fill；训练数据保证 S3 行非空，因此正常样本的 loss/梯度语义不变。

## 明确拒绝的候选

- TND/varlen attention：8 卡稳定步约 4.74/4.14 s，慢于 regular padded 的 3.46/3.61 s。
- CANN `rotary_mode=interleave` 加 shared semantic positions：6 卡旧 rotary 3.14 s/update，interleave 4.10 s，shared positions 保留旧 rotary 3.29 s。两者都关闭，旧 split-half rotary 保持默认。
- 同一 NPU 上 semantic/CFM 两条 stream：二者争用同一组 AICore，测量差异在噪声内；窗口 2 也因语义图保留而 OOM。

## AICore 证据

QKV 优化后的 6 卡 trace 位于 `runs/native_pipe_audit_qkv_trace6_20261117/`。rank 0 的 `step_trace_time.csv` 约为：Computing 2.95 s、Free 0.279 s、Communication 0.753 s、Stage 3.99 s；主要计算仍是 FlashAttention forward/backward 和 MatMul。旧 8 卡 fast-mask trace 的 Computing 约 3.17 s、Free 0.218 s、Stage 3.53 s。剩余空洞主要是 DDP/HCCL 尾部、事件依赖和少量 layout/cast kernel，显存余量本身不会提供额外算力。

trace 中的 28.6 s 是 profiler 开销，不能当作训练吞吐；无 profiler 的 A/B 才用于上述 step 对照。所有候选均使用同一 10 秒数据管线和 `cond_drop_prob=0.2`。
