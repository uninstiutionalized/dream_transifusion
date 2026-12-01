# TIMUSE 论文版 checkpoint 与自训 60k CFM 结果的区分

2026-11-29 核对本地实际权重、历史推理 summary 和指标 JSON。论文版为
Dream Whisper-LW LoRA64 Stage 2 150k + SenSE enhancement FT 9k CFM。
用户表格中的 Clean GT S3 / Dream 两步两行使用的是后来重训的 22 层、10 秒、
20k+40k CFM，应标为“自训 S3 CFM60k（clean GT 条件）”和
“Dream150k + 自训 S3 CFM60k”，不能标为 TIMUSE 论文原始 checkpoint 结果。
Dream 预测这一行的 Dream 权重仍与论文版相同，差异在 CFM 权重和 CFG null 分支。

## 论文版的实际文件

Dream checkpoint（本机存在，2,500,585,677 bytes）：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt
```

Dream 配置：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/config.json
```

CFM checkpoint（本机存在，1,352,018,032 bytes）：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors
```

该 safetensors 的 364 个张量头可读，最后 data offset 与实际数据区长度一致。
这是从 SenSE Base 初始化后增强微调到第 9000 update 的权重。
`checkpoints/SenSE/...` 的旧映射仍指向已搬迁的 `CGY_WORK/code/SenSE/...`，当前已失效；
使用上述真实绝对路径。本次没有重新推理或修改现存模型文件。

论文对应历史推理：Dream legacy 两步，CFM Euler 八步，CFG strength=0.5，
`cfg_null_mode=token_only`，保留 noisy Mel；最大窗口 10 秒，overlap 1 秒，seed=42。
这里的 seed=42 是全局设置；Dream 保存的配置另有 `sense_seed=0`，CFM 采样使用该种子。
历史 summary 中保留了原 CUDA 机器的 `/hpc_stor03/...` 来源路径，新运行应使用上面的本地路径。

## 指标来源与区分

统一输入集为 URGENT2026 track1 nonblind，1023 条，本地 noisy 目录：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy
```

论文对应的历史输出根目录：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2_cfg_token_only
```

`summary.json` 明确记录 Dream checkpoint、CFM 9k、Dream 两步、token-only CFG=0.5
和 1023 条；CFM 八步对应历史 pipeline 默认配置及既有实验记录。
质量来源：`eval/_dnsmos.json`、`eval/_utmos.json`、`eval/_nisqa.json`；
ASR 来源：`eval/urgent2026/urgent2026_metrics.json`（num_utterances=1023）。

| 系统 / 条件 | DNSMOS SIG | BAK | OVRL | P808 | UTMOS | NISQA MOS | CAcc | WER | CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TIMUSE 论文版，Dream150k + CFM FT9k，历史实测 | 3.477 | 4.093 | 3.225 | 3.766 | 2.918 | 4.042 | 0.8061 | 0.3317 | 0.1939 |
| 自训 CFM60k，Clean GT S3 条件 | 3.318 | 3.878 | 2.983 | 3.642 | 2.204 | 3.356 | 0.9120 | 0.1684 | 0.0880 |
| Dream150k 两步 + 自训 CFM60k | 3.363 | 3.984 | 3.074 | 3.691 | 2.359 | 3.698 | 0.8097 | 0.3262 | 0.1903 |

论文版一行是已有历史输出的指标，不是本次 NPU 重新实测；P808/UTMOS 是历史输出的
本地评分，论文未报告这两项。对外比较应标明系统版本和评测来源；如需当前统一环境的
实测表，应按论文权重和推理参数重跑，而不能把自训 60k 行改名冒充论文版。
Clean GT token 属于使用干净参考的 oracle 实验，应与实际 noisy-only 增强系统分开。

用户贴的两行来源目录（相对 Dream-GSR 项目根）：

- `runs/inference_urgent26_aligned10s_gt_s3_60k_20261115`。
- `runs/inference_urgent26_aligned10s_dream_s3_60k_20261115`。

两者质量指标均与各自 `eval_ascend/_*.json` 一致。Dream 结果的 `inference_meta.json`
明确记录自训权重 `runs/cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111/model_60000.pt`、
`cfm_nfe=8`、`cfg_null_mode=token_and_noisy`、`cfg_strength=0.5`、`seed=0`。
CFM 训练配置：`configs/sense_cfm_ascend/emilia_s3_merged_noise_22x1024_10s_20k40k_8npu.yaml`。

历史依据：[实验登记](EXPERIMENT_REGISTRY.md)、
[CFM 9k 训练记录](FINAL_CFM_TRAINING.md)、
[论文对应历史指标](URGENT_70K_TRANSFUSION_30K_20261014.md)。

按用户要求新增 [论文 FT9k + Clean GT S3 的两卡完整补测](TIMUSE_PAPER_GT_S3_URGENT_20261129.md)，
独立保存推理和指标，不能用上表自训 60k oracle 行代替。
