# 历史 UTMOS 2.8+ 推理复测（2026-10-22）

## 目的

复核此前 `UTMOS=2.807` 的 Dream Stage 2 + CFM 推理结果，确认低 UTMOS 是否来自音频输出，还是来自评测设备/运行时差异。

## 被复测的推理版本

- Dream checkpoint：`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`（150k）
- CFM checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors`
- Dream masked decode：2 步
- CFM：8 步；历史推理脚本的目录名为 `legacy_s2`，CFM 采用 noisy condition
- `cfg_strength=0.5`，`decode_strategy=legacy`
- 最长窗口 10 秒，重叠 1 秒；共 1023 条、单声道 24 kHz WAV
- 历史推理产物：`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2/wav/`

## 评测任务

纯质量评测，学习率、warmup step、`cond_drop_prob` 不适用。

| 任务 | 设备/镜像 | 输出 | 结果 |
|---|---|---|---:|
| 历史记录 | 2026-09 NVIDIA/CUDA 评测镜像 | `eval/_utmos.json` | 2.807 |
| 本次复测 | 单 NPU，`eval-ascend-cann8.2-v2`，job `job-179266922735300993232-chenguanyu` | `wav/eval_current_20261022/_utmos.json` | 2.814 |
| CPU 对照 | 同一 Ascend 评测镜像，job `job-179266965577137111887-chenguanyu` | `wav/eval_current_20261022_cpu/_utmos.json` | 2.807 |

本次 NPU、CPU 都使用仓库当前固定的 `tarepan/SpeechMOS:v1.2.0` UTMOS22 strong learner 缓存。NPU 路径 smoke job 为 `job-179266916193663362772-chenguanyu`，确认挂载目录含 1023 条 WAV 且 `torch.npu.is_available()` 为 `True`。

## 逐文件核对

新旧 CSV 均为 1023 行、文件名完全对应，音频元数据均为单声道 24 kHz。历史 CUDA 与本次 NPU 的逐文件分数相关系数为 `0.999994`，平均差值为 `+0.00653`；本次 CPU 全量均值恢复为 `2.807`。

因此此前的 `2.8+` 结果可以由同一批推理 WAV 稳定复现。NPU 的 `2.814` 与 CPU/CUDA 的 `2.807` 是小幅运行时数值偏移，不能解释当前正式 Dream 2 步 + CFM 8 步结果的 `UTMOS=2.324`；后者应优先按新 CFM 输出本身的质量差异继续排查。
