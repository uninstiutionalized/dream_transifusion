# TIMUSE 论文 CFM FT9k + Clean GT S3：URGENT2026 oracle 基线

> 此页为修复前的历史结果：noisy 被独立 peak normalize，与论文 Dream 的原始幅度输入不一致。
> 已安排[保留原始幅度的重测](TIMUSE_PAPER_GT_S3_RAW_GAIN_20261129.md)。下方指标留作审计，不作为修复版结果。

用户要求补论文权重的 clean-token 基线，并指定 VC 两卡推理。
本实验只把论文系统的 Dream 预测 token 替换成配对 clean 音频的 S3 v1 token，
CFM 的音频条件仍来自 noisy；这是使用干净参考的 oracle 实验。

## 数据与生效参数

- 输入 noisy：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
- 配对 clean：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean/0`。
- 已检查 1023 对唯一 ID，clean/noisy 不是同一文件，时长差不超过 1 ms；总时长 8035.342267 秒。
- CFM 权重：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors`。
- 模型配置：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/configs/SenSE_CFM_Enhancement_FT.yaml`；DiT 22×1024、16 heads、S3 4096 类。
- BigVGAN 资产：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x`。
- 推理不训练：学习率、warmup、cond_drop_prob 均不适用。历史 FT 配置为 LR=1e-5、warmup=1000、cond_drop_prob=0，不能把这些当成本次推理参数。
- CFM Euler 8 步，CFG strength=0.5，null=`token_only`，sway=-1，CFM seed=0，match_rms=true；均显式指定。
- 论文 Dream 配置中的全局 seed=42 与 `sense_seed=0` 分别记录；本次没有 Dream 网络调用。
- 最长窗口 10 秒、overlap 1 秒，batch=1/NPU，CFM FP32，24 kHz 输出。
- clean token 沿用已有 oracle 入口：mono → 24 kHz → 整条 peak normalize → 16 kHz → 与 noisy 相同的分窗 → S3 v1。
- BigVGAN Python 使用项目 `third_party/sense` 中已验证的 `index_select` replicate-padding 修复；checkpoint 目录只提供资产。
- checkpoint 在同一个 VC task 内先复制一次到 `/tmp`，保留 `.safetensors` 后缀，再启动两个独立文件分片。

## 输出与运行登记

输出目录：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/gse_baseline/runs/gse_baseline_urgent/timuse_paper_ft9k_clean_s3_20261129
```

- 推理 job：`job-179594392699887275638-chenguanyu`。
- task：`job-179594392699887275638-chenguanyu-master-0`。
- 分区：`pdgpu-sjtu-ai`，调度器选择节点，未固定节点。
- 已完成 `1023/1023` 条，失败 `0`；任务耗时 `40 分 11 秒`。实际节点 `szaic-mlops-npu-0007`，task 分配确为 2 NPU。
- 分配：单 task、2 NPU、16 CPU、96 GB；容器内 `npu:0/1` 各处理一个互斥文件分片。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 入口：`scripts/run_timuse_paper_gt_s3_2npu.sh`。
- 提交命令及状态：输出目录 `submission.json`、`submit.log`。
- 分片日志：`shard0.log`、`shard1.log`；逐条 token 保存为各 shard 下的 `fileid_*.tokens.json`。
- 启动检查时两片已分别产出 18 / 23 条音频；日志确认 S3、CFM、CFM Transformer 和 BigVGAN 均在各自 `npu:0/1`，CFM/声码器首个实际输入也在 NPU；CFG=0.5、token_only、NFE=8、CFM seed=0 均与登记一致。
- `inference_meta.json` 记录 checkpoint/config 哈希、节点、全部推理参数，完成后验证全部 1023 条输出覆盖、长度和有限性。

## 自动评测

输出目录 `evaluation_plan.json` 指定 `scripts/watch_timuse_paper_gt_eval.py` 作为后台控制器，
推理完成后并行启动质量单卡、ASR 两卡，各为单机单 task。
按用户要求取消等待质量评测结束的依赖，复用已有质量 job，同时提交 ASR；
控制器通过文件锁及持久化 job ID 避免重复提交。
控制器宿主 PID=`2807835`（替换原 `2059139`），进程和启动命令记录于 `evaluation_controller.json`。
后续 job ID、状态、命令和 parent job 记录到 `evaluation_state.json`，日志保存到同目录。

- 质量镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`。
- 质量入口：`scripts/run_urgent_quality_single_npu.sh`；DNSMOS CPU ONNX、UTMOS NPU、NISQA NPU。
- ASR 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`。
- ASR 入口：`scripts/run_urgent_asr_4npu.sh`，显式 `ASR_DEVICE_LIST=0,1`，实际仅用两卡。
- ASR：OWSM v3.1 EBF，beam=5、官方语言标签、whisper_basic；CAcc=1−CER。
- ASR checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf`；每卡 batch=1，总计 1023 条，不涉及训练更新。
- ASR 输出：上述推理输出目录下的 `eval_ascend/urgent2026/`。
- ASR job：`job-179594729159585089585-chenguanyu`；parent 推理 job 为 `job-179594392699887275638-chenguanyu`。
- ASR 已确认 `Completed`，单 task、2 NPU、16 CPU、96 GB，节点 `szaic-mlops-npu-0008`；两路分片分别完成 511/512 条，共 1023 条。
- 同期质量 job：`job-179594635789572345121-chenguanyu`；ASR 已独立提交，不再依赖其完成。
- 纯评分阶段学习率、warmup、cond_drop_prob、cfg_strength 均不适用。
- 每项指标验证 1023 条后生成 `metrics_summary.json`，自动更新 baseline 总表，并在本文末尾写入完整指标。
- 指标文件：`eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json`、`urgent2026/urgent2026_metrics.json`。
- W&B 可导入记录：`wandb_inference_metrics.json`、`wandb_evaluation_metrics.json`；不声称已在线同步。

论文预测-token 版历史结果和真实 checkpoint 来源见
[论文 checkpoint 核对](TIMUSE_PAPER_CHECKPOINT_AUDIT_20261129.md)。
本轮 oracle 推理、质量及 ASR 评测全部完成，三份质量 CSV 和 ASR 指标均覆盖 1023 条。
完整汇总为输出目录 `metrics_summary.json`；下表使用本次 FT9k 实测结果。

## 最终指标（自动核对 1023 条）

| SIG | BAK | OVRL | P808 | UTMOS | NISQA_MOS | CAcc | WER | CER |
|---|---|---|---|---|---|---|---|---|
| 3.393 | 3.965 | 3.089 | 3.661 | 2.552 | 3.185 | 0.9113 | 0.1657 | 0.0887 |
