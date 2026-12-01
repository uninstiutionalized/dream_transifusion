# LongCat semantic CFM 60k：URGENT 完整评测

> **2026-11-11 已作废。** 所用旧 CFM 漏了官方 ×32767 幅度约定，旧训练及
> Dream/GT 两路推理结果已按用户要求删除。下文仅供历史追溯；
> 新实验见[官方幅度重训](CFM_LONGCAT_OFFICIAL_22X1024_10S_20K40K_20261111.md)。

## 数据、模型与可比范围

2026-11-08，评测 [LongCat CFM 两阶段训练](CFM_EMILIA_LONGCAT_SEMANTIC_20K40K_20261104.md)
的最终 60,000 update EMA 权重。训练 job `job-179380328996308815712-chenguanyu`
已 Completed，最终 checkpoint 于 2026-11-07 19:45:55（Asia/Shanghai）保存。

- 输入：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`，1023 条。
- Checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/cfm_emilia_longcat_semantic_20k40k_8npu_20261104/model_60000.pt`。
- 训练配置：同训练目录 `resolved_config.yaml`；22 层 × 1024 CFM，8192 语义词表。
- LongCat encoder：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec/ckpts/LongCatAudioCodec_encoder.pt`。
- 输出：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_nonblind_longcat_semantic_cfm60k_20261108/`。

本轮从 **noisy 音频直接提取 LongCat semantic token**，与 noisy Mel 一起送入 CFM，
再经已修复 NPU replicate padding 的 BigVGAN。没有 Dream/S3 预测器，也不使用 clean 音频作为条件。
训练时 token 来自 clean，推理时 token 来自 noisy；这条路径测量当前实际可用的端到端恢复效果。
此前 Dream 2 步预测 S3 token 的结果与本轮存在语义前端差异，且 28 层 S3 CFM 与本轮 22 层
CFM 深度不同，不能作为仅替换 tokenizer 的单变量消融。

## 实际推理和评测参数

- 入口：`scripts/infer_longcat_cfm.py`；CFM 8 步 Euler、sway=-1、CFG=0.5、null=`token_and_noisy`、seed=0。
- CFG 由推理入口显式固定，与训练配置保存的 0.5 一致。推理学习率、warmup 和随机条件丢弃不适用。
- 训练参数：Stage 1 peak LR=7.5e-5、warmup=5000；Stage 2 peak LR=1.5e-5、warmup=0；cond_drop_prob=0.2。
- 10 秒窗口、1 秒重叠、线性交叉淡化；单卡 batch=1，单 task 内 4 NPU，冻结模型 FP32。
- LongCat 输入 16 kHz、约 16.67 token/s；noisy Mel 和声码器输出 24 kHz。
- checkpoint 各复制一次到节点 `/tmp` 后启动 4 个 shard；词表按 8192 严格加载，旧 S3 默认仍为 4096。
- 每个 shard 保留逐 chunk token、设备检查、源代码哈希/快照和推理耗时；全部输出检查 ID、数量、采样率、时长和有限值。

推理镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
质量镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`，单 NPU；
DNSMOS CPU ONNX、UTMOS strong NPU、NISQA NPU batch=8，沿用 `scripts/run_urgent_quality_single_npu.sh`。
ASR 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`，单 task 4 NPU；
OWSM v3.1 EBF、beam=5、官方文本和语言口径，`CAcc=1-CER`，沿用 `scripts/run_urgent_asr_4npu.sh`。
纯指标评测的学习率、warmup、cond_drop_prob 和 CFG 不适用，评测上述 CFG=0.5 输出。

## 作业及结果

推理 parent job：`job-179412004025136616093-chenguanyu`，单 task 4 NPU，初次检查为 Pending，尚未开始计算。
控制器 `scripts/watch_urgent_longcat_eval.py` 在全部推理通过后启动质量
评测，确认 `vc logs` 出现 `[DNSMOS]` 后再启动 ASR。全部指标核对 1023 条后写 `metrics_summary.json`。

运行记录：输出目录的 `inference_job.json`、`evaluation_plan.json`、`evaluation_state.json`。
质量指标：`eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json`；
ASR：`eval_ascend/urgent2026/urgent2026_metrics.json`。指标尚未齐全时不填写分数。

启动前完成推理入口编译/CLI 检查，以及 `tests/test_sense_flow_decoder.py`：20 passed、1 skipped。
跳过的是原 CUDA 实模型检查；本次实际 NPU 加载、词表、输入设备和输出完整性由正式推理检查。
最终 60k checkpoint 的 EMA 已用 vendored 22 层推理模型在 CPU 上严格加载：全部 key 匹配，
340,090,468 参数，embedding 为 `[8193, 512]`；没有使用 strict=False 忽略不兼容参数。
截至 2026-11-08 14:46，推理 task 仍 Pending、未分配节点，尚无输出或指标；
主机后台控制器保持运行，状态及 PID 保存于输出目录，不依赖当前交互会话。
