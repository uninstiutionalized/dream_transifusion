# LongCat semantic CFM：Emilia 20k + 40k

> **2026-11-11 已作废并按用户要求删除训练产物。** 本实验漏了官方 LongCat
> 波形 ×32767 幅度约定；旧 checkpoint 不可再用，相关 Dream/GT 两路推理目录也已删除。
> 下文只保留历史事实，不代表可用模型。详见[问题排查](LONGCAT_TRAIN_INFER_ALIGNMENT_AUDIT_20261111.md)、
> [删除清单](LONGCAT_INVALID_CFM_CLEANUP_20261111.json)与[正式重训](CFM_LONGCAT_OFFICIAL_22X1024_10S_20K40K_20261111.md)。

2026-11-08 核对：训练 job 已 Completed，Stage 2 达到累计 60,000 updates，
`latest.json` 指向 `model_60000.pt`（2026-11-07 19:45:55 保存）。最终训练 loss 0.488884。
已启动[60k URGENT 推理及完整评测](URGENT_LONGCAT_SEMANTIC_CFM_60K_20261108.md)。

> 2026-11-06：独立单步 smoke 目录及其 checkpoint 已清理，正式 8 卡训练保留并继续运行。
> smoke 的必要 JSON 汇总见[清理记录](SMOKE_CLEANUP_20261106.md)。

## 实验

- 训练任务：`job-179380328996308815712-chenguanyu`
- smoke 任务：`job-179380309160661291349-chenguanyu`
- 提交时间：2026-11-04
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`
- 资源：单个 VC task，8 张 Ascend 910B4，节点 `szaic-mlops-npu-0008`
- 初始化：随机 cold-start CFM/DiT
- 配置：`configs/sense_cfm_ascend/emilia_longcat_semantic_20k40k_8npu.yaml`
- step plan：`20k_40k`，Stage 1 目标 20,000 updates，Stage 2 目标 60,000 cumulative updates（新增 40,000）
- 输出：`runs/cfm_emilia_longcat_semantic_20k40k_8npu_20261104`

## 数据和条件

- clean recipe：`configs/data/emilia_ovrl340_noise_full.yaml`
- 质量筛选：原 canonical DNSMOS OVRL > 3.4 的 Emilia 清单；没有使用 ERT 的 UTMOS > 3、NISQA > 3 联合筛选子集。以实际配置和运行目录的 `resolved_config.yaml` 为准（2026-11-06 核对并修正文档）。噪声为统一 DNS/DEMAND/ESC-US/Sound-of-Traffic 池。
- CFM 架构：22 层、1024 dim、16 heads；semantic embedding 词表改为 8192。本次不是 28 层 CFM 配置。
- duration index：`runs/transfusion_clean_durations_emilia_full_20261018/index.json`
- 分桶：统一最长 10 秒，`frames_per_rank=76800`、`max_samples=128`、`window_samples=65536`
- LongCat checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec/ckpts/LongCatAudioCodec_encoder.pt`
- LongCat semantic：16 kHz 输入、约 16.6667 token/s、8192 codebook；训练时每个 rank 在 NPU 加载并运行

## 优化参数

- Stage 1：learning rate `7.5e-5`，warmup `5000`
- Stage 2：learning rate `1.5e-5`，warmup `0`
- `cond_drop_prob=0.2`
- mixed precision：bf16；每卡 CPU threads `4`

## 验证和初始速度

单 NPU smoke 使用临时缩小 batch 完成 1 update：LongCat checkpoint、tokenizer、Mel、CFM forward/backward、梯度设备审计和 checkpoint 写入均通过；`inp/noisy_inp/text/lens` 均在 NPU。正式 8 卡首步因算子编译约 33.0 s；第 2–6 步约 4.1–4.8 s/step，frontend 约 0.5–0.7 s，CFM 约 3.35 s。正式任务日志中的第 10 步记录为 3.06 s（其中 batch 较小）。

正式任务启动时所有 8 个 rank 的 hostname 均为 `job-179380328996308815712-chenguanyu-master-0`，未跨节点。后续 checkpoint 和训练进度以输出目录的 `latest.json`、`metrics.jsonl` 及 VC 日志为准。
