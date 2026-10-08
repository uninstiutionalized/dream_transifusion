# Dream-GSR 实验记录与结果快照

审阅日期：2026-09-29；代码基线：`gyw_dev@967ab97`。本文件汇总当前工作区已有训练和评测记录，配合 [项目总览](../PROJECT_SUMMARY.md) 使用。没有重新运行训练、增强或指标模型，也没有访问外部数据目录。

## 1. 证据与统计口径

- 训练配置优先查看 `runs/<run>/config.json`，实际参数与并行规模查看 `run_metadata.json` / `parameter_summary.json`。源码 YAML 反映当前配方，不一定就是某次历史运行的完整参数。
- 当前有 19 个训练 run config，组成 11 组配方；其中 8 组各有 Stage 1 和 Stage 2。后续配方的完成步数由 checkpoint 文件名及本地 W&B `_step` 摘要交叉确认，没有加载大 checkpoint 验证其张量。
- [experiment_inventory.csv](experiment_inventory.csv) 收录 107 个带音质/说话人评测产物的推理目录：52 个 URGENT nonblind、50 个 AATC、3 个 DNS no-reverb、1 个 DNS with-reverb、1 个 URGENT blind。多个目录属于同一模型的不同 checkpoint/解码设置，**107 不是 107 个独立模型**。
- CSV 保存实际记录到的推理参数、汇总数值、逐指标样本数和来源路径。空白表示对应汇总或参数记录缺失；不将当前代码默认值补成历史事实。`checkpoint_label` 来自目录名，`checkpoint` 来自产物元数据，查证时应同时看两者。
- 本文 DNSMOS 指 OVRL；NISQA 指 NISQA_MOS；SpkSim 为 URGENT RawNet3；WavLM_SpkSim 为 Seed-TTS WavLM-large。后两者使用不同模型，数值不应混为同一种指标。
- URGENT nonblind 的 CAcc 使用真实转写。AATC 的“Delta CAcc”使用 **clean 语音的 OWSM 转写作伪参考**，实现值是 `1 - CER`，并不是 `CAcc(enhanced) - CAcc(noisy)`。跨测试集不能直接比较 CAcc 大小。
- CAcc、CER、WER 先累加全语料编辑计数再计算；说话人和音质指标是逐句均值。CAcc 可以为负数。本次核对 67 份 ASR 汇总公式、301 项音质均值，未发现不一致；DNSMOS CSV 末尾 `Average` 行已排除计数。
- CAcc 的 ESPnet 词表 `.` 路径替换问题已有代码修复。表格使用当前落盘结果；没有重新核查全部 ASR 解码缓存的生成版本，正式报告仍应保留修复/缓存来源。

## 2. 训练实验矩阵

所有“50k → 150k”都是绝对 optimizer step：Stage 1 50k，Stage 2 再训练 100k。大多数后续实验 global batch=16；Dream 通常 4 卡 × 4，Native 通常单卡 16。

| 配方 / 运行记录 | 输入、条件、音频后端 | 数据与任务 | 已有进度 | 完整可训练参数 |
| --- | --- | --- | --- | ---: |
| [24k WavTokenizer 基线](../runs/train_en+mls_lora_24k/config.json) | 固定 3s，Mel+WavLM Transformer，Dream r32，WavTokenizer | en75/mls25，SE | 150k 文件；config 有重建说明 | 无独立参数摘要 |
| [24k S3 固定长](../runs/train_s3_sense_en75+mls25_lora_24k/config.json) | 固定 3s，Mel+WavLM Transformer，Dream r32，S3 | en75/mls25，SE | 150k 文件；config 有重建说明 | 无独立参数摘要 |
| [24k S3 变长+丢包](../runs/train_s3_sense_en75+mls25_varlen_packet_lora_24k/run_metadata.json) | 最长 10s，Mel+WavLM Transformer，Dream r32，S3 | en75/mls25，V1+packet | 150k | 270.370M |
| [24k S3 V2](../runs/train_s3_sense_v2_stage2_hard/run_metadata.json) | 最长 10s，Mel+WavLM Transformer，Dream r32，S3 | en75/mls25，V2 | 50k → 150k | 270.370M |
| [24k S3 V2+ASR](../runs/train_s3_sense_v2_stage2_hard_asr/run_metadata.json) | 同上 | SE 6:1:2，20% 辅助 ASR，V2 | 50k → 150k | 270.370M |
| [16k WavLM r64](../runs/train_s3_sense_16k_wavlm_layerweighted_lora64_stage2/run_metadata.json) | WavLM 24 层加权+MLP，Dream r64，S3 | en75/mls25，V2-16k | 50k → 150k | 207.419M |
| [16k WavLM r128](../runs/train_s3_sense_16k_wavlm_layerweighted_lora128_stage2/run_metadata.json) | 同上，r128/alpha256 | en75/mls25，V2-16k | 50k → 150k | 368.900M |
| [16k Whisper r64](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/run_metadata.json) | Whisper 32 层加权+MLP，Dream r64，S3 | DNSMOS 筛选后 6:1:2，V2-16k | 50k → 150k | 208.337M |
| [16k Whisper Native DLM](../runs/train_s3_sense_16k_whisper_layerweighted_native162m_stage2/run_metadata.json) | Whisper+MLP，scratch 双向 DLM，S3 | 同 Whisper r64，无 prompt | 50k → 150k | 169.466M |
| [16k Whisper Native AR](../runs/train_s3_sense_16k_whisper_layerweighted_native_ar_162m_stage2/run_metadata.json) | Whisper+MLP，scratch causal LLaMA，S3 | 同 Native DLM，NTP+EOS | 50k → 150k | 169.467M |
| [16k Whisper WavTokenizer](../runs/train_wavtokenizer_16k_whisper_layerweighted_lora64_stage2/run_metadata.json) | Whisper+MLP，Dream r64，WavTokenizer 75Hz | 同 Whisper r64；clean 16→24k 提标签 | 50k → 150k | 208.337M |

“Native 162M”是主干预算命名：Native DLM 主干 161.593M，与 Dream r64 的 LoRA 权重 161.481M 接近。包括 embedding、head、条件投影后的完整训练预算仍分别是 169.466M 和 208.337M。参数摘要的总模型量还包含冻结特征提取器；它不等于 tokenizer、CFM、vocoder 全部加载后的端到端部署参数量。

早期 `/root` 服务器的 Small WavTokenizer、约 144M Native、VoiceBank 824 条结果保留在 [历史 README](../README.md)，本次不将其与当前 URGENT/AATC 混为一套结果。

## 3. URGENT nonblind：150k 配方比较

以下各项均为 1,023 条。S3 的 V2/层加权/Native 行使用 clean24k enhancement fine-tuned CFM，默认 noisy 条件；DLM 为 `winner` 32 步，AR 为自回归。WavTokenizer 行直接解码，虽然产物目录也叫 `cfm_clean24k_ft_winner`，它实际上不使用 CFM。CFM 微调权重在记录中同时出现 `.pt` 和 `*_infer.safetensors` 表示；本次未校验两种权重文件的数值等价性。

这张表比较的是完整配方。WavLM/Whisper、SE/SE+ASR 的数据也有变化，不能把差异完全归因于模型中的一个组件。

| 实验（链接至原始评测目录） | OVRL | UTMOS | NISQA_MOS | CAcc | SpkSim | WavLM_SpkSim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mel+WavLM r32，V2](../runs/train_s3_sense_v2_stage2_hard/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/eval/) | 3.160 | 2.752 | 3.868 | 0.7490 | 0.6146 | 0.6725 |
| [Mel+WavLM r32，V2+ASR](../runs/train_s3_sense_v2_stage2_hard_asr/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/eval/) | 3.170 | 2.760 | 3.891 | 0.7338 | 0.6083 | 0.6638 |
| [WavLM 层加权 r64](../runs/train_s3_sense_16k_wavlm_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/eval/) | 3.168 | 2.818 | 3.915 | 0.7580 | 0.6138 | 0.6777 |
| [WavLM 层加权 r128](../runs/train_s3_sense_16k_wavlm_layerweighted_lora128_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/eval/) | 3.181 | 2.839 | 3.932 | 0.7675 | 0.6212 | 0.6812 |
| [Whisper 层加权 r64](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/eval/) | 3.168 | 2.801 | 3.892 | 0.7950 | 0.6308 | 0.6998 |
| [Whisper Native DLM](../runs/train_s3_sense_16k_whisper_layerweighted_native162m_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/eval/) | 3.175 | 2.797 | 3.875 | 0.7799 | 0.6320 | 0.6939 |
| [Whisper Native AR](../runs/train_s3_sense_16k_whisper_layerweighted_native_ar_162m_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft/eval/) | 3.142 | 2.681 | 3.707 | 0.7339 | 0.6181 | 0.6771 |
| [Whisper r64，WavTokenizer](../runs/train_wavtokenizer_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/eval/) | 3.186 | 2.966 | 3.227 | 0.7128 | 0.4966 | 0.5140 |

可以观察到：Whisper r64 的 CAcc 高于当前 WavLM 配方；同条件下 Native DLM 的音质和相似度接近 Dream，CAcc 较低；当前 AR 对照的各项表现低于 Native DLM。WavTokenizer 的 DNSMOS/UTMOS 并不低，但 NISQA、内容和说话人保持明显下降，说明只选一个 MOS 代理不能完成模型选择。

补充早期固定长/变长的同后端记录（S3、pretrained CFM、winner；150k）：

| 实验（链接至原始评测目录） | OVRL | UTMOS | NISQA_MOS | CAcc | SpkSim | WavLM_SpkSim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [固定 3s](../runs/train_s3_sense_en75+mls25_lora_24k/inference_150kstep/urgent2026_nonblind_test/cfm_pretrained_winner/eval/) | 3.066 | 2.481 | 3.420 | 0.7195 | 0.5757 | 0.6322 |
| [变长 10s + packet](../runs/train_s3_sense_en75+mls25_varlen_packet_lora_24k/inference_150kstep/urgent2026_nonblind_test/cfm_pretrained_winner/eval/) | 3.112 | 2.714 | 3.616 | 0.7323 | 0.5802 | 0.6329 |

该对比同时改变长度和退化策略，能支持整套配方的演进，不能单独证明变长或 packet loss 的贡献。

## 4. URGENT nonblind：少步与 CFG

统一 Whisper 条件、150k、微调 CFM、noisy 条件。`legacy 2/4` 是 DLM token 预测的迭代步数，不包括 CFM 求解。未标 `token_only` 的行使用历史 CFG null 方式 `token_and_noisy`；CFG 强度为 0.5，只有明确标 1.0 的行例外。

| 实验（链接至原始评测目录） | OVRL | UTMOS | NISQA_MOS | CAcc | SpkSim | WavLM_SpkSim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Dream r64 / winner 32](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/eval/) | 3.168 | 2.801 | 3.892 | 0.7950 | 0.6308 | 0.6998 |
| [Dream r64 / legacy 2](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2/eval/) | 3.165 | 2.807 | 3.890 | 0.8088 | 0.6450 | 0.7078 |
| [Dream r64 / legacy 2 / token_only](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2_cfg_token_only/eval/) | 3.225 | 2.918 | 4.042 | 0.8061 | 0.6400 | 0.6892 |
| [Dream r64 / legacy 4 / token_only](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s4_cfg_token_only/eval/) | 3.228 | 2.920 | 4.028 | 0.8057 | 0.6314 | 0.6855 |
| [Dream r64 / legacy 4 / token_only / CFG 1.0](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s4_cfg1_token_only/eval/) | 3.233 | 2.924 | 4.097 | 0.8050 | 0.6033 | 0.6709 |
| [Native DLM / winner 32](../runs/train_s3_sense_16k_whisper_layerweighted_native162m_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/eval/) | 3.175 | 2.797 | 3.875 | 0.7799 | 0.6320 | 0.6939 |
| [Native DLM / legacy 2](../runs/train_s3_sense_16k_whisper_layerweighted_native162m_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2/eval/) | 3.170 | 2.789 | 3.888 | 0.7937 | 0.6477 | 0.7044 |
| [Native DLM / legacy 2 / token_only](../runs/train_s3_sense_16k_whisper_layerweighted_native162m_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2_cfg_token_only/eval/) | 3.228 | 2.906 | 4.032 | 0.7883 | 0.6427 | 0.6849 |
| [Native AR / token_only](../runs/train_s3_sense_16k_whisper_layerweighted_native_ar_162m_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_cfg_token_only/eval/) | 3.194 | 2.788 | 3.830 | 0.7284 | 0.6108 | 0.6561 |

阶段性判断：

- Dream legacy 2 的 CAcc 0.8088 高于其 winner 32 的 0.7950，RawNet3 相似度也更高，音质代理接近。因为同时改变策略，不能把增益只解释为减少步数。
- legacy 2 改用 token-only 后，DNSMOS 3.165→3.225、NISQA 3.890→4.042，CAcc 0.8088→0.8061、RawNet3 0.6450→0.6400。它是音质与保持能力的权衡。
- legacy 4 的 token-only 强度从 0.5 提到 1.0 后，NISQA 升高，但 RawNet3 从 0.6314 降到 0.6033。不能只根据音质分数继续增加 CFG。
- 同为 legacy 2，Dream 与 Native DLM 的内容准确度存在差距，音质和说话人指标很接近，适合结合端到端时延/显存选择。

这些是已有产物的描述性比较，未提供置信区间或重复种子显著性检验，也没有在本次审阅中重测硬件时延。

## 5. AATC 300 条：内容保持与音色

CAcc 列是 clean-ASR 伪参考口径。所有表内记录为 150k；除 WavTokenizer 直接解码外，使用微调 CFM/noisy 条件。以下为 token-and-noisy CFG 0.5 的主要对照：

| 实验（链接至原始评测目录） | OVRL | UTMOS | NISQA_MOS | CAcc | SpkSim | WavLM_SpkSim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Dream r64 / winner 32](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/aatc2025_test/cfm_clean24k_ft_winner/eval/) | 3.253 | 3.353 | 4.249 | 0.7923 | 0.6749 | 0.7481 |
| [Dream r64 / legacy 1](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/aatc2025_test/cfm_clean24k_ft_legacy_s1/eval/) | 3.252 | 3.374 | 4.217 | 0.7966 | 0.6862 | 0.7544 |
| [Dream r64 / legacy 2](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/aatc2025_test/cfm_clean24k_ft_legacy_s2/eval/) | 3.255 | 3.391 | 4.228 | 0.7907 | 0.6829 | 0.7535 |
| [Dream r64 / legacy 4](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/aatc2025_test/cfm_clean24k_ft_legacy_s4/eval/) | 3.252 | 3.399 | 4.228 | 0.7952 | 0.6812 | 0.7516 |
| [Native DLM / legacy 2](../runs/train_s3_sense_16k_whisper_layerweighted_native162m_stage2/inference_150kstep/aatc2025_test/cfm_clean24k_ft_legacy_s2/eval/) | 3.248 | 3.374 | 4.207 | 0.7868 | 0.6800 | 0.7510 |
| [Native AR](../runs/train_s3_sense_16k_whisper_layerweighted_native_ar_162m_stage2/inference_150kstep/aatc2025_test/cfm_clean24k_ft/eval/) | 3.208 | 3.249 | 4.017 | 0.7565 | 0.6605 | 0.7294 |
| [Dream r64 / WavTokenizer / winner 32](../runs/train_wavtokenizer_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/aatc2025_test/cfm_clean24k_ft_winner/eval/) | 3.283 | 3.545 | 3.741 | 0.7067 | 0.5270 | 0.5921 |

AATC 的 Dream legacy 1 在这些记录中的伪参考 CAcc 为 0.7966，略高于 legacy 2；这与 URGENT 的排序不完全相同，最终步数应按目标场景选择。该指标衡量的是 ASR 文本一致性，不能替代人工转写准确率。

## 6. CFM 解码器与 oracle 实验

Whisper r64、150k、winner 32，比较 pretrained / enhancement fine-tuned / scratch CFM。下面是 URGENT 1,023 条：

| 实验（链接至原始评测目录） | OVRL | UTMOS | NISQA_MOS | CAcc | SpkSim | WavLM_SpkSim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Pretrained CFM](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_pretrained_winner/eval/) | 3.157 | 2.855 | 3.719 | 0.7945 | 0.6133 | 0.6720 |
| [Fine-tuned CFM](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/eval/) | 3.168 | 2.801 | 3.892 | 0.7950 | 0.6308 | 0.6998 |
| [Scratch CFM](../runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_scratch_winner/eval/) | 3.117 | 2.654 | 3.828 | 0.7948 | 0.6188 | 0.6859 |

微调 CFM 的 NISQA 和说话人保持优于这两组对照，UTMOS 则没有统一提升。decoder 权重是影响最终增强质量的独立变量。

使用 clean waveform 作为 CFM 条件的上限探查（V2+ASR，150k，winner 32）：

| 实验（链接至原始评测目录） | OVRL | UTMOS | NISQA_MOS | CAcc | SpkSim | WavLM_SpkSim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [URGENT / noisy condition](../runs/train_s3_sense_v2_stage2_hard_asr/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/eval/) | 3.170 | 2.760 | 3.891 | 0.7338 | 0.6083 | 0.6638 |
| [URGENT / clean condition（oracle）](../runs/train_s3_sense_v2_stage2_hard_asr/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner_cfm_clean/eval/) | 3.155 | 2.717 | 3.946 | 0.8205 | 0.7840 | 0.8407 |

| 实验（链接至原始评测目录） | OVRL | UTMOS | NISQA_MOS | SpkSim | WavLM_SpkSim |
| --- | ---: | ---: | ---: | ---: | ---: |
| [AATC / noisy condition](../runs/train_s3_sense_v2_stage2_hard_asr/inference_150kstep/aatc2025_test/cfm_clean24k_ft_winner/eval/) | 3.240 | 3.294 | 4.204 | 0.6572 | 0.7331 |
| [AATC / clean condition（oracle）](../runs/train_s3_sense_v2_stage2_hard_asr/inference_150kstep/aatc2025_test/cfm_clean24k_ft_winner_cfm_clean/eval/) | 3.266 | 3.361 | 4.357 | 0.9084 | 0.9272 |

Dream 仍以 noisy speech 为输入，但 CFM 获得了 clean 参考，特别是 AATC RawNet3 达 0.9084。它揭示了波形条件对音色保持的作用，不能作为实际输入只有 noisy 时的增强成绩。

`reconsider` 已有代码与测试，但本次收录的表中没有可用于上述标准对照的独立结果，暂不评价它是否优于 legacy/winner。

## 7. 其他评测与工程产物

- Whisper r64 150k 的 DNS 2020 no-reverb / with-reverb 各有 150 条结果：DNSMOS 3.413 / 3.411，NISQA 4.933 / 4.899；对应表项在 CSV 中。没有本地同条件 noisy 汇总纳入本表，因此这些绝对分数不直接代表提升量。
- URGENT blind 有 840 条非侵入式评测：DNSMOS 3.056、UTMOS 2.634、NISQA 3.775。没有参考文本/clean，因此不报告 CAcc 和参考型相似度；存在输出不等于确认已提交比赛。
- [训练退化听音页](../demos/degradation_preview_16k_lw_lora64/index.html)、[FSD50K 人声筛选预览](../demos/fsd50k_human_voice_preview/index.html)、[URGENT 听音页](../demos/urgent2026_track1_nonblind.html) 已存在。
- 本地 `_demo_audio_out_*` 与 `_demo_air_out_*` 保留 Whisper r64 150k、legacy 4 的真实录音增强产物，记录为 1 条和 2 条成功。这些小样例不充当全量质量或 RTF benchmark；目录名提到的 CFG 设置不能替代完整 decoder 元数据。
- `_smoke_aatc_delta_cacc` 是 5 条流程 smoke，CAcc 0.5165，不属于 AATC 300 条的模型对照。
- `outputs/packet_loss_dnsmos_probe` 有 1,023 条丢包探查，实际平均丢包率约 5.775%，用于退化和指标行为分析。

## 8. 可用于下一轮实验的判断

优先考虑 Dream+Whisper r64 的少步 S3/SenSE 配方，同时保留 Native DLM 作为计算成本对照。应按目标分别观察 CAcc、RawNet3/WavLM 相似度、音质代理和实际听感，而不是根据一个最高分宣布总冠军。

下一轮严格消融需要固定 clean/noise/RIR 清单、语言比例、时长桶、CFM checkpoint、noisy 条件来源、推理步数/策略、CFG null 方式、seed 和评测样本集合。尤其要将 Whisper 表示收益与数据筛选收益分开，将 ASR 任务收益与 SE 数据配比变化分开，并对速度实测保留 GPU、batch 和完整两阶段解码配置。

本次为只读审阅后生成的文档与 CSV 快照。运行环境缺少 torch/pytest/NumPy 等，未完成运行时测试；静态语法、配置引用和指标一致性检查见项目总览末尾。
