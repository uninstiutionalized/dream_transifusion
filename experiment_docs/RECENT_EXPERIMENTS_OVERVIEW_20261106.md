# 近期实验总览（2026-11-06）

> 2026-11-30：最新配置、数据与结果入口见[统一资产总览](PROJECT_INVENTORY_20261130.md)。
> Dream Transfusion专属配置已按用户要求删除；本文保留历史记录。
> 闲置smoke/性能测试输出及摘要位置见[本次清理表](inventory_20261130/CLEANUP.md)。

> 2026-11-11 修订：旧 L01 LongCat CFM 因漏了官方波形 ×32767 已作废，训练产物及
> Dream/GT 两路推理结果已删除，下文 L01 快照仅作历史记录。
> 当前替代任务为 [LongCat 官方幅度 22 层/10s/20k＋40k](CFM_LONGCAT_OFFICIAL_22X1024_10S_20K40K_20261111.md)，
> 与同期 [S3 22 层基线](CFM_EMILIA_S3_22X1024_10S_20K40K_20261111.md) 对齐。

本页整理 2026 年 10–11 月的主要训练、评测和正确性排查。运行进度快照为
**2026-11-06 12:18（Asia/Shanghai）**。只统计已经执行的工作；计划、测速和 smoke
不作为完成的正式训练计数。本次整理没有提交新任务或改动运行中的训练。

2026-11-06 后续按用户要求清理 smoke/debug 临时输出：已删除 46 个目录和 13 个
零散文件，约 37.31 GiB；一个旧 debug 目录因所有者 ACL 写权限限制仍保留。
正式训练、完整评测、数据索引及关键正确性证据保留，详见
[清理清单与未完成项](SMOKE_CLEANUP_20261106.md)。

## 主要训练实验

| 编号 | 实验 | 做了什么 | 已核对的训练/评测状态 | 原始记录 |
| --- | --- | --- | --- | --- |
| C01 | Emilia + MLS CFM | 原始 22 层 CFM，混合 clean，balanced/hard 两阶段 | 30k + 60k，90k checkpoint 存在；已有 30k/50k/70k/90k 历史评测 | [训练](CFM_CURRICULUM_20261008.md)、[指标](URGENT_CFM_SUMMARY_20261015.md) |
| C02 | Emilia-only CFM | 去掉 MLS，Emilia 按条目均匀采样；与 C01 比较数据配方 | 90k checkpoint 当前存在；已登记的最终评测是 **80k**，不能改标为 90k | [训练](CFM_EMILIA_UNIFORM_20261009.md)、[指标](URGENT_CFM_SUMMARY_20261015.md) |
| C03 | 旧 SenSE 配方复现 | 原 SenSE 在线管线，Emilia + noise-100h | 完成 87.5k；已有 30k/50k/70k/87.5k 历史评测 | [指标与输出登记](URGENT_CFM_SUMMARY_20261015.md) |
| C04（已删除） | 28 层 CFM + 新合并噪声池 | 28×1024 声学模型；canonical Emilia，实际训练上限 **30 秒**，701.62 h 噪声池 | 原完成 20k + 40k；2026-11-24 按用户要求删除训练目录和全部 checkpoint，退出当前实验清单；历史评测保留 | [删除记录](CFM_EMILIA_ESCUS_TRAFFIC_28X1024_20261018.md)、[历史评测](URGENT_DREAM2_CFM8_EVAL_20261022.md) |
| C05 | SenSE 原配方 + 全噪声复现 | 22 层 CFM，EN/ZH clean；原 SenSE 30 秒管线，798.53 h 噪声 | 完成 87.5k；全量 URGENT 指标可核验 | [训练](SENSE_PAPER_FULL_NOISE_20261017.md)、[评测](URGENT_SENSE_PAPER_FULL_NOISE_87500_20261023.md) |
| C06 | SenSE + ERT 三指标 clean 子集 | DNSMOS OVRL >3.4 且 UTMOS >3 且 NISQA >3；保持 C05 噪声/RIR 和 SenSE 管线 | 完成 87.5k；11 月 4 日完成推理及完整评测 | [训练及评测](SENSE_PAPER_ERT_QUALITY_87500_20261029.md) |
| T02 | Dream-7B 冻结语义基线 | Dream 逐层 latent K/V 作为 flow 条件，但语义冻结、K/V 不反传；只训练声学 | 完成 30k + 60k，90k 完整评测；作为后续联合训练起点 | [训练](TRANSFUSION_DREAM7B_30K60K_10S_NPU_20261019.md)、[评测](URGENT_TRANSFUSION_DREAM7B_90K_20261030.md) |
| T03 | Dream-7B 逐层 K/V 联合训练 | 从 T02 重建完整模型状态；S3/DLM loss + flow loss，flow 经全部 28 层 K/V 反传到 Dream LoRA | **本地 8 卡运行中**；新增 20k + 40k，快照 update 56；无推理质量结果 | [配置、初始化与梯度验证](TRANSFUSION_JOINT_FROM90K_20K40K_20261106.md) |
| L02 | LongCat official semantic CFM | 官方 ×32767 幅度；22 层、Emilia/合并噪声、10s，训练参数与同期 S3 对齐 | 2026-11-11 新提交单机8卡，20k＋40k；旧L01已作废删除 | [训练](CFM_LONGCAT_OFFICIAL_22X1024_10S_20K40K_20261111.md) |

旧 Dream 90k 是冻结语义的声学初始化基线；不能将其称为已经完成了本次要求的
Dream 联合 Transfusion。T03 是当前 Dream-7B 路线的联合训练。

2026-11-06 按用户要求暂不继续 T01（Qwen3-0.6B Transfusion），已从本页主实验清单移出。
已删除 `runs/transfusion_fast_8npu_20261009/`（约 11 GB，含 checkpoint、日志和训练产物）；
删除前确认没有该实验进程引用。历史推理目录
`runs/inference_urgent26_nonblind_transfusion_30k_20261014/` 和
`runs/inference_urgent26_nonblind_transfusion_full_20261015/` 在清理前已不存在。
保留代码、配置和[历史训练文档](TRANSFUSION_FAST_8NPU_20261009.md)，结果不再列作可用产物。

## URGENT 已有主要结果

测试输入固定为 URGENT 2026 nonblind **1023 条**：
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。

以下 CFM 行均接同一个预训练 Dream Stage-2 150k：
`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`，
Dream legacy 2 步、CFM Euler 8 NFE、CFG 0.5、null=`token_and_noisy`、10 秒窗口/1 秒重叠。
T02 是自身 Dream latent 路线，Dream 2 步 + flow 8 步，不能视作仅替换 CFM 权重的消融。
质量指标越高越好，WER/CER 越低越好，`CAcc=1-CER`。

| 模型 / 训练组 | 评测 checkpoint | SIG | BAK | OVRL | P808 | UTMOS | NISQA | CAcc | WER | CER | 本次来源核验 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 官方 SenSE Base，未微调 | 官方发布权重 | 3.407 | 4.090 | 3.162 | 3.679 | 2.855 | 3.684 | 0.8060 | 0.3281 | 0.1940 | 历史实验文档 |
| C01 Emilia + MLS | 90k | 3.387 | 4.001 | 3.104 | 3.703 | 2.439 | 3.678 | 0.8132 | 0.3214 | 0.1868 | 历史实验文档 |
| C02 Emilia-only | **80k** | 3.399 | 4.013 | 3.118 | 3.705 | 2.454 | 3.752 | 0.8137 | 0.3193 | 0.1863 | 历史实验文档 |
| C03 旧 SenSE 配方 | 87.5k | 3.369 | 4.052 | 3.112 | 3.682 | 2.606 | 3.392 | 0.8108 | 0.3235 | 0.1892 | 历史实验文档 |
| C04 28 层 CFM + 合并噪声（权重已删除） | 60k | 3.364 | 3.980 | 3.072 | 3.687 | 2.324 | 3.635 | 0.8076 | 0.3261 | 0.1924 | 历史评测，原始指标 JSON |
| C05 SenSE 全噪声 | 87.5k | 3.375 | 4.054 | 3.118 | 3.685 | 2.618 | 3.438 | 0.8102 | 0.3271 | 0.1898 | 原始指标 JSON |
| C06 SenSE 三指标 clean 子集 | 87.5k | 3.396 | 4.073 | 3.146 | 3.717 | 2.749 | 3.685 | 0.8032 | 0.3336 | 0.1968 | 原始指标 JSON |
| T02 Dream 冻结语义基线 | 90k | 3.200 | 3.563 | 2.805 | 3.398 | 1.829 | 2.990 | 0.6110 | 0.5610 | 0.3890 | 原始指标 JSON |

目前可直接核验的 C06 相对 C05：OVRL `+0.028`、UTMOS `+0.131`、NISQA `+0.247`；
WER `+0.0065`，CER `+0.0070`。感知指标更好，内容识别没有同步改善。
C06 clean 同时由 EN/ZH 变为六语种，且其推理已在 BigVGAN 修复之后；C05 在修复之前。
因此这不是单变量筛选消融，不能把全部差异归因于三指标筛选。

T02 的低分来自 10 月 30 日推理，也早于声码器修复；未找到修复后完整复测。
当前结果说明该次端到端输出较差，尚不能排除声码器错误的影响或据此否定联合训练路线。

## 两个正在运行的实验

| 项目 | T03 Dream 联合训练 | L01 LongCat CFM |
| --- | --- | --- |
| 运行位置 | 本地 `szaic-hpc-debug-0003`，容器 `495519a6f877`，8 NPU | VC 单 task、8 NPU，`szaic-mlops-npu-0008` |
| job / controller | 无 VC job；controller PID `116854` | `job-179380328996308815712-chenguanyu` |
| 步数快照 | 新增 56 / 60,000，Stage 1 | 32,811 / 60,000，Stage 2；保存到 32,500 |
| 耗时窗口 | 启动以来 56 步平均 10.91 s/update，含首步编译 | 最近 100 步平均 4.06 s/update |
| 训练条件 | Dream LoRA64；S3/DLM、flow loss 各权重 1；28 层 K/V 梯度均已实测 | 冻结 LongCat semantic 编码器；8192 词表；22 层 CFM |
| 单卡 batch 预算 | 19,200 Mel 帧，最多 128 条；无累积 | 76,800 Mel 帧，最多 128 条 |
| LR Stage 1 → 2 | 语义 `5e-5 → 1e-5`；声学 `1e-4 → 2e-5` | `7.5e-5 → 1.5e-5` |
| warmup Stage 1 → 2 | 两支路 `2000 → 0` | `5000 → 0` |
| cond_drop_prob | 0.2 | 0.2 |
| cfg_strength | 训练不适用；保存推理设置 0.5 | 训练不适用；保存推理设置 0.5 |
| 初始化 | T02 90k 模型状态；优化器/计步重新开始 | CFM 随机初始化；LongCat encoder 用发布权重 |
| 新输出 | `runs/transfusion_dream7b_joint_from90k_20k40k_20261106/` | `runs/cfm_emilia_longcat_semantic_20k40k_8npu_20261104/` |

两者都用 `configs/data/emilia_ovrl340_noise_full.yaml`，即原 DNSMOS OVRL >3.4 Emilia，
不是 C06 的 ERT 三指标子集。两者都采用最长 10 秒、超长随机截取、按时长动态组批。
L01 旧文档误写为三指标子集，本次依据实际配置快照纠正；没有改动训练数据。

训练镜像均为 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
T03 每步 batch 比 T02 小，因此速度和有效音频曝光量不能只按 update 数直接对齐。

## 数据和管线要区分的地方

- **canonical DNSMOS Emilia**：`configs/data/emilia_ovrl340_noise_full.yaml`，
  原本地 8,553,229 条清单；合并去人声噪声池约 701.62 h；
  T02/T03/L01 使用最长 10 秒的动态时长组批；已删除的 C04 历史上限为 30 秒。
  没有固定“每 1 秒/2 秒一个桶”；超过 10 秒随机截取，短音频保留原长。
- **ERT 三指标子集**：DNSMOS OVRL >3.4 且 UTMOS >3 且 NISQA >3，匹配本地音频后
  **2,740,031 条、7,753.975732 h、六语种**。仅这里列出的 C06 使用。
  数据定义见 [子集记录](../docs/EMILIA_ERT_QUALITY_SUBSET_20261029.md)。
- **SenSE 原配方全噪声管线**：C05/C06 都保留最长 30 秒、全量时长排序、逐轮遍历；
  329,108 条噪声 / 798.534722 h，60,248 条 RIR。不能写成统一 10 秒 replacement sampler。
- C01/C02 是更早的 30 秒 CFM 配方；C03 也属于 SenSE 原配方。
  测试时的 10 秒滑窗不等于它们训练时的裁剪上限。

## 已做的对照、诊断与工程实验

| 工作 | 已得到的证据 | 记录 |
| --- | --- | --- |
| 官方 Base 复测、Dream 步数对照 | 官方 Base + Dream 2 步 UTMOS 2.855；历史 32 步也是 2.855，两次还涉及解码策略/运行环境差异 | [官方复测](URGENT_70K_TRANSFUSION_30K_20261014.md) |
| 配对 clean-S3 条件对照 | 三组 CFM 共用同一份 clean-S3；无参考感知指标没有变成更高的上界，不能据此判断语义或 ASR | [clean-S3 对照](URGENT_CLEAN_S3_CFM_20261014.md) |
| 历史 UTMOS 2.8+ 复核 | 同一批旧 FT9k WAV：历史 CUDA 2.807、当前 CPU 2.807、当前 NPU 2.814；评测器漂移不足以解释新模型低分 | [UTMOS 复核](UTMOS_RECHECK_LEGACY_S2_20261022.md) |
| CodeSwitch 内容保真 | ASRU2019 1000 条；Qwen-ASR mixed CER：Raw 0.05616 → GSR 0.06278；49 条变差、37 条变好，已整理 10 个带 GT 的试听样例 | [主实验](CODESWITCH_ASRU2019_TIMUSE_20261017.md)、[10 个样例](CODESWITCH_ASR_REGRESSION_EXAMPLES_20261101.md) |
| BigVGAN CPU/NPU 正确性 | 真实 364 帧 Mel 可触发 NPU 3D replicate padding 覆写内部数据；以等价 `index_select` 替代，继续留在 NPU；并非所有 WER=1 样例都归因于该问题 | [算子与速度证据](bigvgan_codeswitch_cpu_npu_20261104.md) |
| FlashAttention / 8 卡速度 | profiler 确认 CANN FlashAttention 前后向；10 秒分桶减少 padding，CFM 测速约 5 s/update、冻结 Dream 约 9–10 s/update；属于不同模型/batch 的测量 | [CFM 速度](CFM_30K60K_LOCAL8_SPEED_20261019.md)、[Dream 审计](TRANSFUSION_DREAM7B_FAST10S_LOCAL8_AUDIT_20261018.md) |
| LongCat 环境与数值核验 | 独立环境、CPU/NPU semantic 支路核验；输入同为 16 kHz，S3 50 Hz/4096 码本，LongCat 约 16.67 Hz/8192，内部维数均为 1280 | [对比](LONGCAT_S3_SEMANTIC_COMPARISON_20261104.md) |

CodeSwitch 的英文词 WER、mixed CER 与 URGENT 的官方多语种 WER 定义不同，不能直接放在一列比较。
BigVGAN 修复前后的 CodeSwitch 全量 ASR 尚未完成统一复测；旧轻微退化不能直接解释成语义重构错误。

更早的 9 月实验还包含冷启动 CFM、冷启动 Bridge、原架构热启动 CFM、legacy-input
热启动 Bridge，以及 CFM 1/2/4/8/32 NFE 对照。它们使用 Dream 32 步，单独保留在
[9 月 CFM/Bridge 汇总](RESULTS_SUMMARY_URGENT_20260922.md)和
[历史实验登记](EXPERIMENT_REGISTRY.md)，不混入上面的 Dream 2 步主表。

## Checkpoint、配置与指标位置

以下相对路径以项目根
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr` 为基准。

| 编号 | checkpoint / 训练目录 | 生效配置来源 | 推理输出目录 |
| --- | --- | --- | --- |
| C01 | `runs/cfm_emilia_mls_lang721_30k60k_8npu_20261008/model_90000.pt` | 同目录 `resolved_config.yaml` | `runs/inference_urgent26_nonblind_cfm_eval/emilia_mls_final`（历史登记位置，本次未找到） |
| C02 | `runs/cfm_emilia_uniform_30k60k_8npu_20261009/model_80000.pt`；同目录另有 `model_90000.pt` | 同目录 `resolved_config.yaml` | `runs/inference_urgent26_nonblind_cfm_70k_20261014/guxiaoyu_emilia_uniform_final`（历史登记位置，本次未找到） |
| C03 | `../SenSE/runs/cfm_emilia_4x_8npu_20261008/resume_10000_keepall_20261009/model_87500.pt` | [历史记录](URGENT_70K_TRANSFUSION_30K_20261014.md)所列 SenSE 配置 | `runs/inference_urgent26_nonblind_cfm_full_20261015/sense_87500`（历史登记位置，本次未找到） |
| C04（已删除） | 训练目录和全部 checkpoint 已于 2026-11-24 删除 | [历史配置说明及删除记录](CFM_EMILIA_ESCUS_TRAFFIC_28X1024_20261018.md) | `runs/inference_urgent26_nonblind_dream2_cfm8_20261022/output`（历史评测保留） |
| C05 | `runs/sense_paper_emilia_escus_traffic_full_noise_614400_87500_8npu_npu_frontend_20261017/model_87500.pt` | 同目录 `resolved_config.yaml` 和源码快照 | `runs/inference_urgent26_nonblind_sense_paper_87500_dream2_cfm8_20261023` |
| C06 | `runs/sense_paper_ert_quality_full_noise_87500_8npu_20261029/model_87500.pt` | 同目录 `config.yaml`、`resolved_config.yaml` 和源码快照 | `runs/inference_urgent26_nonblind_sense_ert_quality_87500_dream2_cfm8_20261104` |
| T02 | `runs/transfusion_dream7b_30k60k_10s_npu/stage2/model_90000.pt` | 同目录 `config.json` | `runs/inference_urgent26_nonblind_transfusion_dream7b_90k_dlm2_fm8_20261030` |
| T03 | `runs/transfusion_dream7b_joint_from90k_20k40k_20261106/stage1/`；本快照尚未到首次 5k 保存 | 同目录 `config.json`；`configs/transfusion/dream7b_joint_from90k_20k40k_stage{1,2}.yaml` | 尚未推理 |
| L02 | `runs/cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111`（新训练目录） | `configs/sense_cfm_ascend/emilia_longcat_official_22x1024_10s_20k40k_8npu.yaml` | 旧L01 checkpoint及两路推理已删除 |

官方 Base 权重为
`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE/SenSE_Base/SenSE_CFM.safetensors`。
其 2 步推理历史登记目录为 `runs/inference_urgent26_nonblind_official_cfm_dream2_20261014`，
本次该位置未找到。这里的“未找到”不代表已经确定被删除或没有其他归档位置。

C04/C05/C06/T02 的原始指标文件均已实际读取：推理目录下
`eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json` 和
`eval_ascend/urgent2026/urgent2026_metrics.json`；ASR 汇总均记录 1023 条。
官方/C01/C02/C03 的数值本次来自上面链接的历史文档，不能声称重新检查了逐文件分数。

质量评测镜像为 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`；
ASR 镜像为 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`。
历史及已完成任务的 job ID、节点、镜像、batch 和命令详见对应单项记录。

## 后续结果应补齐的缺口

1. 等待 L01、T03 达到可评测 checkpoint；两条线目前没有支持质量优劣判断的结果。
2. 对旧 Dream 90k 和关键 CFM 对照统一采用修复后的 BigVGAN 复测，才能收紧跨版本比较。
3. C02 90k 权重已存在，但已登记指标仍是 80k；不要拿 80k 指标充作 90k。
4. 找回或确认早期推理/指标归档位置，补齐历史结果的可核验来源。

以上为整理后发现的待办，本次没有自动启动这些评测。
