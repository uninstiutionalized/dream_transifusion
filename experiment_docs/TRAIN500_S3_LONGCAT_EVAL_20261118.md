# 训练同分布 500 条：S3 / LongCat CFM 对照

## 数据与运行配置

- 项目根目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`，下文路径均相对此根目录。
- 数据：`runs/diagnostic_train500_longcat_gt_cfm60k_20261115_rerun/dataset/{clean,noisy}`；配对清单为同目录 `pairs.jsonl`。
- 500 对，24 kHz，最长 10 s，总长 4142.72 s。来自生产 FrameSampler、Emilia 训练源与第二阶段 hard 退化；属于训练同分布诊断，不是独立留出的泛化测试集。
- 完整原句 215 条，随机截取 285 条。原文来自 `CGY_WORK/dataset/sense_emilia_selected_20261005/metadata/*.jsonl`，按原音频 ID 精确匹配。
- 原始语言标签：zh 258 / en 216 / de 12 / ja 5 / fr 5 / ko 4。其中有 21 条标记 zh 但文本为英文，抽查 clean ASR 也为英文。保留原始标签并对各组使用相同提示，分语言结果按原标签分组。
- 抽查 `fileid_1/8/126/381`：从原始 MP3 按训练的重采样、归一化和记录的 crop offset 重建，与导出 clean 的最大绝对误差不超过 `1.2e-7`，符合 PCM_24 量化误差；未发现文件错配。记录：`runs/diagnostic_train500_comparison_20261118/source_audio_spotcheck.json`。
- 本次全部使用本机 Docker，最多 4 张 NPU；没有 VC job。推理 batch=1，EMA 权重，Euler 8 步，CFG=0.5，`token_and_noisy` 空条件，seed=0，10 s 窗口 / 1 s 重叠。
- 对应训练均为 22 层：S3 和 clean LongCat 为 8 卡 20k+40k；noisy LongCat 为 4 卡 40k+80k。两阶段 LR `7.5e-5/1.5e-5`，warmup `5000/0`，训练 `cond_drop_prob=0.2`。推理/评测 LR、warmup、随机条件丢弃不适用。
- 完整绝对路径、checkpoint、语义来源和输出配置：[TRAIN500_S3_LONGCAT_EVAL_20261118.json](TRAIN500_S3_LONGCAT_EVAL_20261118.json)。

| 条件 | checkpoint | 音频输出 |
|---|---|---|
| Clean S3 token + CFM | `runs/cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111/model_60000.pt` | `runs/diagnostic_train500_s3_gt_cfm60k_20261118/s3_gt_cfm60k` |
| Clean LongCat token + CFM（已有） | `runs/cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111/model_60000.pt` | `runs/diagnostic_train500_longcat_gt_cfm60k_20261115_rerun/inference` |
| Noisy LongCat token + CFM | `runs/cfm_emilia_longcat_noisy_official_22x1024_10s_40k80k_4npu_20261112/model_120000.pt` | `runs/diagnostic_train500_longcat_noisy_cfm120k_20261118_preserve` |

三组都输入同一份 noisy Mel。S3 / clean LongCat 从配对 clean 音频提取语义，noisy LongCat 直接从 noisy 音频提取语义；均不使用 Dream。

## 幅度核查与修正

训练数据源先按整句 peak 归一化，再随机裁剪；退化器只在输出 peak > 1 时缩放。导出的 500 对音频已经包含这些操作：clean 有 95 条 peak 不等于 1，noisy 有 291 条。

最初 noisy LongCat 推理复用了对外部录音进行 peak 归一化的路径，在本诊断集上重复缩放了已导出的训练音频。`runs/diagnostic_train500_longcat_noisy_cfm120k_20261118` 的推理和质量分数因此仅保留作追溯，不进入最终比较。修正版使用 `--preserve-input-amplitude`，仅重采样而不重新归一化，结果写入后缀 `_preserve` 的新目录。S3 和已有 clean LongCat 路径保留了导出幅度，无须重跑。LongCat 语义分支仍使用官方 `float * 32767.0`，CFM Mel 不乘该系数。

相关脚本：`scripts/infer_longcat_cfm.py`、`scripts/run_train500_longcat_gt.py`。该选项不改变现有外部录音推理的默认行为。

## ASR 定义

- 模型：`evaluation/espnet/owsm_v3.1_ebf`，beam=5；音频转为 16 kHz；采用 URGENT `whisper_basic` 文本归一化和官方 edit-count 定义。
- `original_text_untruncated`：仅对 215 条完整音频与 Emilia 原文计算 WER/CER/CAcc，包含 clean 音频基准。
- `clean_asr_all`：对全部 500 条，以同一识别器在 clean 音频上的转写作为伪参考，衡量增强后内容保持情况。此项不是人工 GT 准确率，不能直接与 URGENT 的原文 WER 横比。
- CAcc = 1 - corpus CER。WER 按空格分词；中文/日文以 CER 为主要参考。原始 Emilia 文本存在转写错误，因此必须连同 clean 基准阅读原文评分。
- 禁止将随机截取的 10 s 音频与未截取的整句文本直接评分。
- 脚本：`scripts/eval_train500_asr.py`。每张物理 NPU 对应一个单设备容器，容器内显式设置 `npu:0`；模型在各组之间复用。
- 缓存：各音频输出目录的 `eval_asr/urgent2026/transcripts.{1,2,3,4}.jsonl`。

## 运行登记与结果位置

- CFM 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- ASR 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`。
- 质量镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`。
- 本地控制脚本/日志：`runs/diagnostic_train500_comparison_20261118/run_local.sh` 和同目录 `*.log`；修正版推理及后续 ASR 用物理 NPU 2–5，其他用户的 6–7 不使用。
- 节点：`szaic-hpc-debug-0003`；本地控制进程 PID 1097625（VC job ID 不适用）。
- 容器名：`train500-noisy-preserve-cgy-20261118`、`train500-quality-cgy-20261118`、`train500-asr-cgy-{1,2,3,4}-20261118`。
- DNSMOS CANN provider 首次失败，正式分数使用 CPU ONNX provider；UTMOS / NISQA 使用 NPU。clean 质量分数复用同一 500 条的已有结果。
- 质量 JSON：S3 根输出的 `eval_train500/summary.json`；两组 LongCat 音频输出目录的 `eval_train500/summary.json`。
- 合并结果：`runs/diagnostic_train500_comparison_20261118/comparison.json`，逐条 ASR 和语言分组分数在同目录各组子目录。
- W&B：最终合并离线 run 名 `train500_s3_longcat_asr_comparison_20261118`，目录为合并输出下 `wandb/`，含各组真实语义来源、checkpoint、质量与两套 ASR 指标。早期质量脚本把语义来源硬编码为 `clean_gt_longcat`，旧的 S3 / noisy LongCat 离线标签不可据此解释；以本合并 run 的明确配置为准。

当前状态：三组推理、质量评测和 ASR 全部完成（每组 500 条）；修正版 noisy LongCat 四卡推理共 609.15 s、0 失败。

| 条件 | SIG | BAK | OVRL | P.808 | UTMOS | NISQA |
|---|---:|---:|---:|---:|---:|---:|
| Clean 音频 | 3.655 | 4.134 | 3.414 | 3.944 | 3.326 | 4.098 |
| Clean S3 token + CFM60k | 3.594 | 4.147 | 3.363 | 3.955 | 2.815 | 4.034 |
| Clean LongCat token + CFM60k | 3.572 | 4.141 | 3.339 | 3.954 | 2.673 | 4.033 |
| Noisy LongCat token + CFM120k | 3.607 | 4.156 | 3.380 | 3.975 | 2.813 | 4.057 |

### ASR 结果

| 条件 | 原文 WER ↓（215 条完整片段） | 原文 CER ↓ | 原文 CAcc ↑ | 相对 clean 转写 WER ↓（500 条） | 相对 clean 转写 CER ↓ | 相对 clean CAcc ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Clean 音频 | 0.1858 | 0.0864 | 0.9136 | 0 | 0 | 1.0000 |
| Clean S3 token + CFM60k | 0.2101 | 0.1009 | 0.8991 | 0.1743 | 0.0938 | 0.9062 |
| Clean LongCat token + CFM60k | 0.3303 | 0.1946 | 0.8054 | 0.3020 | 0.1922 | 0.8078 |
| Noisy LongCat token + CFM120k | 0.3280 | 0.1878 | 0.8122 | 0.2579 | 0.1629 | 0.8371 |

原文 ASR 只对未截取的 215 条计算；相对 clean 转写是同一 OWSM 在 clean 音频上的转写作为伪参考，覆盖 500 条，主要衡量增强后的内容保持。结果文件为 `runs/diagnostic_train500_comparison_20261118/comparison.json`，逐条结果在各组的 `original_text_untruncated/` 和 `clean_asr_all/` 子目录。S3 比两组 LongCat 保留得更好；noisy LongCat 比 clean LongCat 稍好，但仍明显落后 S3。质量指标与 ASR 指标的排名不完全一致，不能只用 DNSMOS/UTMOS 判断语义内容保持。
