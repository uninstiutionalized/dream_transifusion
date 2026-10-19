# URGENT CAcc 补测（2026-10-15）

本轮把 CAcc 纳入默认 URGENT 评测。完整内容指标由项目已有
`evaluation.urgent2026` 模块计算：OWSM v3.1 EBF、官方 `text`/`utt2lang`、beam size 5，
先生成逐条 transcript，再按官方字符级 CER 汇总 `CAcc = 1 - CER`，同时保存 WER。

质量指标和 ASR 使用不同运行时：DNSMOS/UTMOS/NISQA 使用 Ascend quality 镜像，
OWSM/CAcc 使用 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`。
单个 VC task 内使用 4 个本地 NPU 分片，不跨节点；每个 ASR worker 用独立 `TMPDIR`
准备 ESPnet 配置，避免并发写模型 YAML 缓存。

默认入口：

```bash
ASR_DEVICE_LIST=0,1,2,3 scripts/run_urgent_asr_4npu.sh <inference-dir>
```

结果写入 `<inference-dir>/eval_ascend/urgent2026/`，包括
`urgent2026_metrics.json`、`RESULTS.txt`、`WER.scp`、`CER.scp` 和逐条 CSV。
`scripts/run_cfm_quality_4npu.sh` 默认也会尝试调用 ASR；如果质量镜像不含 ESPnet，
使用上面的专用入口补跑。

## 补测清单

| 实验组 | 50k | 70k | 最终 checkpoint |
| --- | --- | --- | --- |
| Emilia + MLS 主线 | 已有 WAV，补 CAcc | 已有 WAV，补 CAcc | `model_90000.pt`，已补生成 WAV |
| Emilia-only 均匀采样 | 已补生成 WAV | 已有 WAV，补 CAcc | 当前最终可用为 `model_80000.pt`，已补生成 WAV |
| SenSE 配方复现 | 已有 WAV，补 CAcc | 已有 WAV，补 CAcc | 目标 87.5k，训练结束并保存后补生成/评测 |

推理统一使用 Dream 2 步、CFM Euler 8 NFE、`cfg_strength=0.5`、10 秒上限窗口和 1 秒重叠。
纯推理不使用学习率、warmup 或训练条件丢弃概率。

## 作业

| 作业 | 用途 | 状态 |
| --- | --- | --- |
| `job-179203608280349471582-chenguanyu` | 缺失 CFM checkpoint 推理 | Running |
| `job-179203900654216125373-chenguanyu` | 主线/已有输出 CAcc，4 NPU | Running |

首轮 CAcc 任务因多个 worker 共享 ESPnet 临时 YAML 导致 PyYAML `ScannerError`，已停止；
随后通过进程独立缓存目录重启。最终数值以各目录的
`eval_ascend/urgent2026/urgent2026_metrics.json` 为准。
