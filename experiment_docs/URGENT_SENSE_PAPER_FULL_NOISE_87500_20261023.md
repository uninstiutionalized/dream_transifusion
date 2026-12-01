# 新数据 Sense 87.5k URGENT 复现（2026-10-23）

> 2026-11-06：独立单条 smoke 输出目录已清理，正式 1023 条输出及指标保留。
> 删除登记见[清理记录](SMOKE_CLEANUP_20261106.md)。

## 训练 checkpoint

本次评测使用新数据全噪声复现的最终 checkpoint：

`runs/sense_paper_emilia_escus_traffic_full_noise_614400_87500_8npu_npu_frontend_20261017/model_87500.pt`

这不是旧的 `SenSE 配方复现` 87.5k 结果。新任务使用 Emilia + DNS/DEMAND/ESC-US/Sound of Traffic 全噪声清单，global frame budget 为 `614400`（每卡 `76800`，8 卡），随机冷启动，BF16；训练配置为学习率 `7.5e-5`、warmup `5000`、`cond_drop_prob=0.2`，目标 `87500` updates。训练时八个 rank 的 CFM、S3 和 DSP 均记录为对应 NPU。

## 推理

- Dream checkpoint：`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`
- Dream masked decoding：2 步，`decode_strategy=legacy`，temperature 0
- CFM：`model_87500.pt`，Euler 8 NFE
- `cfg_strength=0.5`，`cfg_null_mode=token_and_noisy`，seed 0
- 最长 10 秒窗口，1 秒重叠；统一 URGENT 2026 nonblind 1023 条输入
- 输出：`runs/inference_urgent26_nonblind_sense_paper_87500_dream2_cfm8_20261023/`
- 推理 job：`job-179274073753593436295-chenguanyu`，单 VC task、8 NPU、同一节点 `szaic-mlops-npu-0008`，1023/1023 成功、0 failed；各 shard 日志均为 `device=npu:<rank>`，未出现 fallback 或 traceback
- 单条 smoke job：`job-179274026669138718432-chenguanyu`，确认 checkpoint 可加载并成功解码

## 评测

质量评测使用统一的 CPU ONNX DNSMOS + NPU UTMOS/NISQA 路径；ASR 使用 4 NPU OWSM、beam size 5。

- 质量 job：`job-179274221262359790565-chenguanyu`，Completed，输出 `eval_ascend/`
- ASR job：`job-179274285415919839661-chenguanyu`，Completed，1023/1023 条
- 纯评测不适用学习率、warmup 和训练 `cond_drop_prob`；推理 `cfg_strength=0.5`

| 训练组 | checkpoint | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | DNSMOS P808 | UTMOS | NISQA MOS | CAcc | WER | CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧 SenSE 配方复现 | 87.5k | 3.369 | 4.052 | 3.112 | 3.682 | 2.606 | 3.392 | 0.8108 | 0.3235 | 0.1892 |
| 新数据全噪声复现 | 87.5k | **3.375** | **4.054** | **3.118** | **3.685** | **2.618** | **3.438** | 0.8102 | 0.3271 | 0.1898 |

新数据相对旧 87.5k 的变化为：SIG `+0.006`、BAK `+0.002`、OVRL `+0.006`、P808 `+0.003`、UTMOS `+0.012`、NISQA `+0.046`；CAcc `-0.0006`、WER `+0.0036`、CER `+0.0006`。因此新数据复现的感知质量有小幅提升，NISQA 提升最明显；内容识别基本持平，但 WER 略差，尚未形成全面优势。

原始指标文件：

- `eval_ascend/_dnsmos.json`
- `eval_ascend/_utmos.json`
- `eval_ascend/_nisqa.json`
- `eval_ascend/urgent2026/urgent2026_metrics.json`
