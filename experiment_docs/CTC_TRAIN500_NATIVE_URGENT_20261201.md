# CTC 同分布 500 条与 Native 联合模型 URGENT 评测

项目根目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`。下文相对路径均以此为根目录。

## 数据、checkpoint 与实际推理配置

| 项目 | OmniASR-CTC + CFM canonical | Native Audio DLM + CFM 联合模型 |
|---|---|---|
| 数据 | 固定的训练同分布 500 对 | URGENT2026 track1 nonblind 1023 条 |
| checkpoint | `runs/ctc_latent_cfm_20k40k_canonical_20261125/stage2/model_60000.pt` | `runs/native_latent_cfm_joint_20k40k/stage2/model_60000.pt` |
| 训练配置 | `configs/transfusion/ctc_latent_cfm_20k40k_stage{1,2}.yaml` | `configs/transfusion/native_latent_cfm_joint_20k40k_stage{1,2}.yaml` |
| 结构 | 冻结 CTC 最后一层 1024 维 → 768 → 512 → 原始 22 层 CFM | Native DLM 19×768 → 768 → 512 → 原始 22 层 CFM，CE+CFM 联合训练 |
| 训练预算 | 8 卡、76800 frames/rank、20k+40k | 历史 8 卡、38400 frames/rank、20k+40k，只有 canonical 名义帧预算的一半 |
| 条件 | noisy 音频的 CTC latent | noisy 音频条件下 Native 两步预测的 latent |
| 推理 | CFM 8 步、CFG 0.5、10s 窗口/1s 重叠、seed 0、逐条 | Native 2 步、CFM 8 步、CFG 0.5、10s 窗口/1s 重叠、seed 0、逐条 |
| 权重类型 | checkpoint 的 `model`，无 EMA | checkpoint 的 `model`，无 EMA |
| 输出目录 | `runs/diagnostic_train500_ctc_latent_cfm_20261201` | `runs/inference_urgent26_native_latent_cfm60k_20261201` |

推理/评分不使用学习率、warmup 或随机条件丢弃。checkpoint 保存的 stage2 配置中两个优化器组的 LR 均为 `1.5e-5`、warmup 0、训练 `cond_drop_prob=0.2`；推理 CFG 0.5 由命令行显式覆盖。训练的语义/声学 CFG 空条件共同丢弃。两组推理均在本机 `szaic-hpc-debug-0003` 的 NPU 4/5/6 运行，batch=1；没有新增 VC 任务。

输入路径：

- CTC noisy：`runs/diagnostic_train500_longcat_gt_cfm60k_20261115_rerun/dataset/noisy`；clean、`pairs.jsonl` 在同级目录。这是 500 对、4142.72 秒、最多 10 秒的训练源诊断数据，非独立留出测试集。
- Native noisy：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
- BigVGAN：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x`。

推理入口为 `enhance_joint_cfm.inference`；两组启动脚本为 `scripts/run_ctc_latent_cfm_train500_local3.sh` 和 `scripts/run_native_latent_cfm_urgent_local3.sh`。逐片 `summary.json` 保存 checkpoint 配置与设备审计，`manifest.jsonl` 保存逐条生成记录。代码加载 `payload['model']`；CTC 评测 JSON 中原有的 EMA 标签已经改正，该标签修正不改变音频。已导出的 train500 noisy 音频经此入口保持原始幅度，不做二次 peak 归一化。

## 质量结果

| 模型 / 数据 | 条数 | SIG | BAK | OVRL | P.808 | UTMOS | NISQA MOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| CTC canonical / 同分布 500 | 500 | 3.411 | 4.015 | 3.130 | 3.671 | 2.014 | 2.870 |
| Native 联合模型 / URGENT | 1023 | 2.875 | 2.531 | 2.090 | 2.855 | 1.310 | 1.884 |

Native URGENT ASR：CAcc **0.1676**、WER **0.9245**、CER **0.8324**，已核对 1023 个唯一 ID，无缺失。Native 历史帧预算较小，不能将此结果当作与 canonical 等训练量的架构对照。

CTC 训练同分布 ASR 已完成四片，每片 125 条，退出码均为 0。原文 ASR 仅评 215 条未截取音频；全部 500 条另以 clean 音频的同一 OWSM 转写作为伪参考，避免拿 10 秒裁剪片段与整句文本比较。口径与 [S3/LongCat 同分布结果](TRAIN500_S3_LONGCAT_EVAL_20261118.md) 相同。

| 模型 / 同分布 500 对 | SIG | BAK | OVRL | P.808 | UTMOS | NISQA | 原文 CAcc ↑（215 条） | 原文 WER ↓ | 原文 CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean 音频 | 3.655 | 4.134 | 3.414 | 3.944 | 3.326 | 4.098 | 0.9136 | 0.1858 | 0.0864 |
| Clean S3 token + CFM60k（已有） | 3.594 | 4.147 | 3.363 | 3.955 | 2.815 | 4.034 | 0.8991 | 0.2101 | 0.1009 |
| Clean LongCat token + CFM60k（已有） | 3.572 | 4.141 | 3.339 | 3.954 | 2.673 | 4.033 | 0.8054 | 0.3303 | 0.1946 |
| Noisy LongCat token + CFM120k（已有） | 3.607 | 4.156 | 3.380 | 3.975 | 2.813 | 4.057 | 0.8122 | 0.3280 | 0.1878 |
| Noisy CTC latent + CFM60k（本次） | 3.411 | 4.015 | 3.130 | 3.671 | 2.014 | 2.870 | 0.7877 | 0.3537 | 0.2123 |

| 模型 | 相对 clean 转写 CAcc ↑（500 条） | WER ↓ | CER ↓ |
|---|---:|---:|---:|
| Clean S3 token + CFM60k | 0.9062 | 0.1743 | 0.0938 |
| Clean LongCat token + CFM60k | 0.8078 | 0.3020 | 0.1922 |
| Noisy LongCat token + CFM120k | 0.8371 | 0.2579 | 0.1629 |
| Noisy CTC latent + CFM60k | 0.7831 | 0.3393 | 0.2169 |

质量是 500 条全量均值；原文 ASR 是共同的 215 条未截取子集，不与 URGENT 1023 条直接横比。S3/clean LongCat 得到 clean 语义，CTC/noisy LongCat 得到 noisy 语义，不能把这一表完全归因于 encoder 架构。所有旧行均引用既有固定集结果，未重新生成。

## 评测完整性与文件

- CTC 全量推理 500/500；评分只扫描 `flat/` 的 500 个绝对路径符号链接。旧 `eval_train500*` 中除 `eval_train500_final/` 外均为失败/不完整尝试，不能引用为最终结果；曾递归统计根目录和 shard 副本的结果不纳入比较。
- CTC 最终质量：`runs/diagnostic_train500_ctc_latent_cfm_20261201/eval_train500_final/summary.json`；逐条 `enhanced_{dnsmos,utmos,nisqa}.csv`。DNSMOS CSV 的 Average 行不计入 500 条。
- CTC ASR：同输出目录 `flat/eval_asr/urgent2026/transcripts.{1,2,3,4}.jsonl` 与 `completion.{1,2,3,4}.json`；评分后汇总为输出根目录 `comparison.json`，配置 [TRAIN500_CTC_LATENT_CFM_EVAL_20261201.json](TRAIN500_CTC_LATENT_CFM_EVAL_20261201.json)。
- Native 最终质量：输出目录 `eval_ascend/_{dnsmos,utmos,nisqa}.json`；每项 1023 条（DNSMOS CSV 另有 Average）。ASR 为 `eval_ascend/urgent2026/urgent2026_metrics.json`，其 `.1/.2` 转写分别 511/512 条。
- 质量镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`；DNSMOS CPU ONNX、UTMOS NPU 单条、NISQA NPU batch=8。
- ASR 镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`；OWSM v3.1 EBF、beam 5、batch=1、16kHz、URGENT whisper_basic 规范。
- 推理镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- CTC 质量容器 `17e40e1f2e89`，NPU4，退出码 0；ASR job1 `dd0da04a5971` / NPU6、job2 `c62b13262cdb` / NPU4、job3 `3fcbb57f2068` / NPU6、job4 `808de46b628e` / NPU4 全部退出 0。最终 CPU 评分容器名 `cgy-ctc-train500-final-score-20261201`，评分成功并写入 `score_final.log`。
- Native ASR job1 续跑容器 `13b16e9f7e05` 与 `c9dd463df3a3`，NPU5，转写缓存完整；最终评分仅使用 `.1/.2` 两片。
- W&B：推理各 shard 保留离线 run；CTC 质量离线 run `lqv4880h` 位于 `eval_train500_final/wandb/`。最终汇总另外保存结构化 W&B 指标文件。
- 两组输出根目录均写入 `quality_integrity.json`，核对各质量 CSV 与期望音频 ID 集相同；Native 的 `metrics_summary.json` 和 `wandb_evaluation_metrics.json`、CTC 的 `comparison.json` 和最终离线 W&B run 已保存。

当前证据显示 CTC 的训练同分布生成质量仍低于此前同集 S3/LongCat，对 URGENT 的分布偏移不能单独解释其全部差距。该对照尚未定位训练目标、采样或条件表示中的具体原因，不能仅凭训练 loss 接近认定生成质量接近。
