# TIMUSE 论文 FT9k Clean GT S3：修复 noisy 幅度后重测

本次仅重跑 Clean GT S3 oracle 基线。旧补测对 noisy 独立 peak normalize，
随后 `match_rms=true` 将输出匹配到放大后的 noisy；历史论文 Dream 推理保留 noisy 原始幅度。
此次显式使用 `--noisy-normalization none`。clean token 提取、RMS 匹配及 PCM16 保存规则保持不变，
不添加输出限幅器（`output_peak_guard=false`）。

## 依据与验证

- 旧全量输出有 381/1023 条触及 PCM16 饱和边界，历史 Dream 输出为 95/1023。
- 10 条定点诊断中，旧幅度路径重放与旧结果逐样本相同；保留原幅度后饱和文件从 6 条降至 1 条。
- 这些诊断样本偏向坏例，不能据此估计全量指标，也不能认定幅度解释了全部质量差距。
- 审计及诊断输出：`../gse_baseline/runs/gse_baseline_urgent/timuse_paper_gt_audit_20261129/`。
- 修复前结果单独保留：[旧补测记录](TIMUSE_PAPER_GT_S3_URGENT_20261129.md)。

## 数据、模型和参数

- noisy：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
- clean：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean/0`。
- 全部 1023 对；最长窗口 10 秒，overlap 1 秒；短音频保持自身长度。
- CFM：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors`。
- 配置：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/configs/SenSE_CFM_Enhancement_FT.yaml`；22 层、1024 维、S3 v1。
- BigVGAN：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x`；沿用已验证的 NPU replicate-padding 修复。
- 无 Dream 网络：clean mono → 24 kHz → 整条 clean peak normalize → 16 kHz → 对齐窗口 → S3。
- noisy 原始幅度 → 原始采样率直接重采样至 CFM 24 kHz；`match_rms=true`。
- CFM FP32、Euler 8 步、CFG=0.5、null=`token_only`、sway=-1、CFM seed=0；CLI 显式设置 CFG。
- 全局/扰动 seed=42；输出 24 kHz PCM16。
- 推理不训练：学习率、warmup step、cond_drop_prob 不适用；目标为 1023 条，无 optimizer update。
- 单 task、2 NPU、每卡 batch=1、16 CPU、96 GB；不固定节点。

## 输出与评测

输出绝对路径：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/gse_baseline/runs/gse_baseline_urgent/timuse_paper_ft9k_clean_s3_raw_gain_20261129
```

- 入口：`scripts/run_timuse_paper_gt_s3_2npu.sh OUTPUT none`。
- 推理镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 推理完成并验证幅度策略、1023 条覆盖及长度后，控制器并行提交质量 1 NPU 和 ASR 2 NPU。
- 质量镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`；DNSMOS CPU ONNX 8 workers、UTMOS NPU 单条、NISQA NPU batch=8。
- ASR 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`；OWSM v3.1 EBF、beam=5、每卡 batch=1、官方语言标签、whisper_basic，CAcc=1−CER。
- ASR checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf`。
- 纯评测学习率、warmup、cond_drop_prob 和 cfg_strength 均不适用。
- 推理 job/节点见 `submission.json`、`inference_meta.json`；子评测 job、parent job 和状态见 `evaluation_state.json`。
- 每条 token 与幅度策略保存于 `shard*/fileid_*.tokens.json`、`shard*/manifest.jsonl`。
- 指标保存于 `eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json`、`urgent2026/urgent2026_metrics.json`；汇总 `metrics_summary.json`。
- W&B 可导入结构化记录：`wandb_inference_metrics.json`、`wandb_evaluation_metrics.json`；未声明在线同步。
- 主 baseline 总表采用本次修复路径；未完成前标为 pending，避免继续引用旧幅度结果。
- 历史 Dream 来自 CUDA，本次为 NPU；本次修复不等于完成两系统同设备重测。

## 作业登记

- 推理 job：`job-179595149112015263689-chenguanyu`。
- task：`job-179595149112015263689-chenguanyu-master-0`。
- 已确认 Running，实际 2 NPU，节点 `szaic-mlops-npu-0008`；两个文件分片位于同一 task。
- 自动评测控制器 PID：`3828555`；命令和状态见输出目录 `evaluation_controller.json`、`evaluation_state.json`。
- 已通过 `tests/test_inference_backend.py` 全部 41 项测试，包含 raw/peak 幅度策略及默认 PCM16 导出检查；Python 编译检查及 shell 语法检查通过。
- 任务启动已确认 1023 对输入，实际 metadata 为 `noisy_normalization=none`、`output_peak_guard=false`、`cfg_strength=0.5`。
- 两片实际产出已核验 9 / 8 条；日志确认 S3、CFM、BigVGAN 在各自 `npu:0/1`。抽查两片前 2 条的 clean token/chunk 与旧运行完全一致，输出额外 gain=1；记录见 `startup_checks.json`。
- 推理、质量及 ASR 评测均已完成，完整覆盖 1023 条；最终指标见下表。

## 最终指标（自动核对 1023 条）

- quality: `job-179595397821153984050-chenguanyu`，状态 complete，1 NPU。
- asr: `job-179595398075478587298-chenguanyu`，状态 complete，2 NPU。

| SIG | BAK | OVRL | P808 | UTMOS | NISQA_MOS | CAcc | WER | CER |
|---|---|---|---|---|---|---|---|---|
| 3.441 | 4.013 | 3.149 | 3.688 | 2.637 | 3.521 | 0.9187 | 0.1567 | 0.0813 |

幅度修正前后：UTMOS 2.552 → 2.637，NISQA MOS 3.185 → 3.521，DNSMOS OVRL 3.089 → 3.149，WER 0.1657 → 0.1567。这组论文版确实因 noisy 幅度修复改善，不能与自训 60k 的 fresh-token 重测混为一谈。

[自训 60k Clean GT 最新结果](S3_CFM60K_CLEAN_GT_FIXED_20261129.md)为 OVRL=2.986、UTMOS=2.202、NISQA=3.356、CAcc=0.9109、WER=0.1709、CER=0.0891，九项指标均低于本次论文版对应表现（WER/CER 越低越好）。两组都是 1023 条、CFM8、CFG0.5、10s/1s，但各自沿用不同 CFG 空条件定义：论文版 token_only，自训版 token_and_noisy。因此此表是完整系统配置的结果比较，不能单独归因于 checkpoint。
