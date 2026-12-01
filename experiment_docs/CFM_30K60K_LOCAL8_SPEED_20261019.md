# CFM 30k/60k 单机 8 卡速度诊断（2026-10-19）

> 2026-11-06：按用户要求，下文的 6-update 速度测试、nockpt A/B 目录、临时 checkpoint
> 和 profiler trace 已清理；统计结论保留。必要 JSON 汇总及删除范围见
> [清理记录](SMOKE_CLEANUP_20261106.md)，原始临时路径不再可用。

本次按统一的 `30k_60k` step plan 做本地单机 8 卡诊断，目标是确认实际每步速度、动态时长组批和 Ascend FlashAttention 路由。任务没有提交 VC；使用本机容器 `495519a6f877`，节点为 `szaic-hpc-debug-0003`，镜像为
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。

## 启动和有效配置

- 输出：`runs/cfm_emilia_escus_traffic_28x1024_30k60k_speed_local8_20261019/`
- 配置：该目录的 `config.yaml` / `resolved_config.yaml`
- 初始化：随机初始化 CFM/DiT，没有 resume checkpoint
- world size：8，8 个 rank 全部在同一节点，设备为 `npu:0`--`npu:7`
- 每卡帧预算：`frames_per_rank=76800`，最多 128 条，单条最大 10 s
- Stage 1：累计 update 30,000，LR `7.5e-5`，warmup `5000`
- Stage 2：累计 update 90,000（新增 60,000），LR `1.5e-5`，warmup `0`
- `cond_drop_prob=0.2`，`audio_drop_prob=0`
- 训练任务不适用 `cfg_strength`（配置中的 `0.5` 仅供推理）
- 本轮诊断实际运行 6 个 update，写出 `model_3.pt` 和 `model_6.pt`

## 实测速度

权威记录在 `metrics.jsonl`。第 1 步包含算子编译、初始化和首次预取，Stage 切换时第 4 步包含 DataLoader/退化器重建，因此单独列出：

| update | stage | 整步 | data | frontend | CFM compute |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 32.407 s | 3.699 s | 11.024 s | 8.177 s |
| 2 | 1 | 4.975 s | 0.095 s | 0.483 s | 4.240 s |
| 3 | 1 | 5.048 s | 0.219 s | 0.543 s | 4.248 s |
| 4 | 2 | 22.382 s | 11.714 s | 0.508 s | 4.244 s |
| 5 | 2 | 4.982 s | 0.113 s | 0.486 s | 4.228 s |
| 6 | 2 | 4.873 s | 0.129 s | 0.488 s | 4.234 s |

排除首步和 Stage 切换预取后，Stage 1 稳态平均 **5.012 s/update**，Stage 2 稳态平均 **4.927 s/update**；CFM forward/backward 和通信约 **4.23 s**，稳定 frontend 约 **0.49--0.51 s**。每步有效帧约 607,147，padding fraction 约 `5e-5`，说明当前动态组批几乎没有 padding 浪费。按当前速度粗略估计完整 90k updates 约 125 小时，尚未计 checkpoint 和偶发数据预取尖峰。

每卡峰值 allocated 约 24.1--25.7 GiB（rank 0 约 27.6 GiB），总显存 64 GiB；本轮没有 OOM、HCCL 或 ACL 错误。

## 分桶和 10 秒裁剪

当前入口使用 `enhance_cfm.batching.FrameSampler`，没有固定的“每 1 秒/2 秒一个桶”。流程是：按实际音频时长换算的 Mel 帧数排序，在 `window_samples=65536` 的随机窗口内动态组 batch；最长样本的帧数乘以 batch 条数不能超过每卡 `76800`，并且每卡最多 128 条。`max_seconds=10.0` 是单条样本的裁剪上限和组批约束，不是桶宽。

在 `enhance_cfm/data.py` 中，音频源使用 `sample_size=10*24000`、`variable_length=True`、`random_crop=True`：超过 10 秒的文件从合法起点随机截取 10 秒；短于 10 秒的文件保留原长，不补齐到 10 秒。每个 ticket 的 draw seed 固定了该次预取的随机结果，但同一文件再次抽到时通常会得到新的截取位置。

`76800` Mel 帧按 24 kHz、hop 256 折算为每卡约 **819.2 秒（13.65 分钟）音频预算**；8 卡名义上限为 614,400 帧，约 109.2 分钟，实际本轮每步有效约 1.80 小时。

## FlashAttention 诊断

CFM DiT 的注意力实现调用 `torch.nn.functional.scaled_dot_product_attention`。在同一 Ascend 910B4/CANN 8.2 容器中，对无 mask 和带变长 mask 的代表性调用进行 `torch_npu.profiler` 采样，两个 trace 都出现：

- `npu::npu_fusion_attention`
- `aclnnFlashAttentionScore`

带 mask 的 trace 还记录了必要的 `aclnnLogicalNot`，随后仍进入 FlashAttentionScore。产物位于：

- `runs/cfm_emilia_escus_traffic_28x1024_30k60k_speed_local8_20261019/sdpa_profile_20261019/`
- `runs/cfm_emilia_escus_traffic_28x1024_30k60k_speed_local8_20261019/sdpa_mask_profile_20261019/`

因此当前 CFM attention backend 已启用 Ascend FlashAttention 路径；本轮约 4.23 s 的主要计算时间不能归因于 FlashAttention 未启用。此前 Dream Transfusion 的真实 8 卡 trace 也记录了 `aclnnFlashAttentionVarLenScore` 及其 backward。

## 和此前 10 秒级实验的差异

此前约 9--10 s/update 的记录主要是 Dream-7B Transfusion 全链路：包含 frontend、Dream/Qwen 语义 DLM（约 3.35 s）、acoustic FM forward（约 1.21 s）和 backward/DDP（约 4.03 s）。本次只训练 CFM DiT 和其 S3/Mel 前端，模型参数约 426M，没有 Dream-7B 语义 DLM 或 Whisper 语义支路，因此不能把两个数字当成同一个模型的优化前后对照。

若和旧的论文 CFM 任务比较，旧配置的单条上限是 30 s；本次是 10 s。两者全局帧预算接近，但旧任务可能产生最长约 2,813 帧的 attention 序列，本次上限约 937 帧。自注意力对序列长度的开销近似二次增长，10 s 上限会显著降低最重 batch 的计算时间。当前 `checkpoint_activations` 仍保持开启；关闭它的 A/B 反而 OOM，所以加速来源不是牺牲 checkpoint 重算。

## 后续优化方向

已做隔离 A/B：保持 8 卡、76,800 帧/卡、BF16、动态组批和所有训练超参不变，仅将 `model.checkpoint_activations` 改为 `false`。第一步在 attention 处 OOM，单卡已经分配约 52--54 GiB，还要申请 5.30 GiB；8 个 rank 全部退出，日志在
`runs/cfm_emilia_escus_traffic_28x1024_30k60k_nockpt_ab_20261019/train.log`。因此不能关闭 activation checkpointing 来换取速度，正式配置必须保留 `true`。

当前稳定前端只占约 0.5 s，继续优化应优先针对 4.23 s 的 CFM forward/backward 和 DDP/HCCL 同步，再做单独的 frame budget、通信 bucket 或 DiT FFN/kernel 融合 A/B。任何正式训练仍需使用统一的 `30k_60k` 配置和当前 76,800 帧/卡要求。
