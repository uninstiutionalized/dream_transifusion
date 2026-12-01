# URGENT noisy LongCat CFM 120k 推理评测

本轮评测的是 noisy LongCat semantic CFM 两阶段训练最终权重，使用 URGENT 2026 Track-1 nonblind 的 1023 条 noisy 音频。

- 输入：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`
- CFM 训练目录：`runs/cfm_emilia_longcat_noisy_official_22x1024_10s_40k80k_4npu_20261112`
- checkpoint：`model_120000.pt`，累计 120k（40k+80k）
- 输出：`runs/inference_urgent26_nonblind_longcat_noisy_cfm120k_20261118`
- 语义条件：从同一条 noisy 输入提取 LongCat token，未使用 clean reference
- 输入约定：16 kHz 和 24 kHz 均先重采样，再按整条音频峰值归一化
- 推理：CFM Euler 8 步、`cfg_strength=0.5`、`cfg_null_mode=token_and_noisy`、seed 0、10 秒窗口、1 秒重叠，EMA 权重
- 推理资源：本机 NPU 0–3，四个 worker
- ASR：OWSM v3.1 EBF，beam 5；四个独立容器分别绑定一张本机 NPU，避免共享可见设备列表触发 Ascend 507035

## 结果

| DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | P.808 | UTMOS | NISQA MOS | CAcc | WER | CER |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.269 | 3.909 | 2.963 | 3.559 | 2.042 | 3.147 | 0.7054 | 0.4777 | 0.2946 |

原始指标位于输出目录的 `eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json` 和 `eval_ascend/urgent2026/urgent2026_metrics.json`。完整参数与输入约定见同目录 `evaluation_record.json`；离线 W&B run 位于 `wandb/`。
