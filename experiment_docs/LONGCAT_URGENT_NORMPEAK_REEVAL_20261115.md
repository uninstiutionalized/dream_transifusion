# LongCat URGENT 波形一致性修复与复评（2026-11-15）

## 目的

检查 LongCat CFM/Dream 训练与 URGENT 推理是否使用了相同的 WAV 幅度约定，并重新评测修复后的结果。

数据固定为 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`，共 1023 条；clean GT 为同一 Track1 下 `nonblind_with_label/simulation_non_blind/clean/0`。

## 发现和修复

训练数据管线在目标采样率重采样后执行整条音频峰值归一化。旧推理入口直接使用原始 URGENT noisy WAV，导致 LongCat fbank/semantic token 的输入幅度与训练不一致；样例 noisy 峰值最低约 0.20，旧 token 与修复 token 的逐位置相同率为 60.0%～99.4%。

修复后的统一路径为：

1. 重采样到目标采样率；
2. 对整条音频除以绝对峰值；
3. Dream 路径使用 16 kHz 输入，CFM 条件使用 24 kHz 输入；
4. LongCat 语义编码使用官方 normalized float `×32767.0`，8192 codebook、约 16.67 token/s。

审计任务 `job-179473485863306601232-chenguanyu` 已 Completed。6 条跨采样率样例全部通过：CFM 训练式 clean token == 修复版 GT token，Dream 训练式 noisy token == 修复版推理 token。

代码位置：

- `enhance_dream/inference.py`
- `scripts/infer_urgent_gt_token_cfm_4npu.py`
- `enhance_cfm/longcat_frontend.py`
- `scripts/audit_longcat_train_infer_waveform.py`

## 修复版推理

两组均使用 10 秒上限、1 秒 overlap、Dream 2 步、CFM Euler 8 步、`cfg_strength=0.5`、`cfg_null_mode=token_and_noisy`、seed 0、4 NPU 单机任务。

- GT LongCat：`runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115`
  - 推理任务：`job-179473497922448571310-chenguanyu`
  - 评测质量：`job-179473656890845673840-chenguanyu`
  - 评测 ASR：`job-179473657987869275264-chenguanyu`
- Dream LongCat：`runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115`
  - 推理任务：`job-179473497936020089956-chenguanyu`
  - 评测质量：`job-179473713574480495894-chenguanyu`
  - 评测 ASR：`job-179473714600928394810-chenguanyu`

Dream token 与 clean GT LongCat token 在相同窗口上比较 141,574 个 token，准确率为 0.395835。该数值表示 Dream 两步语义预测误差，不是 WAV 训练/推理不一致；GT LongCat 组绕过 Dream，只用于隔离 CFM。

## 结果

| 输入 token | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | DNSMOS P808 | UTMOS | NISQA MOS | CAcc | WER | CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean GT LongCat | 3.203 | 3.859 | 2.886 | 3.518 | 1.889 | 3.068 | 0.6784 | 0.5016 | 0.3216 |
| Dream LongCat | 3.199 | 3.858 | 2.883 | 3.518 | 1.888 | 3.064 | 0.6762 | 0.5049 | 0.3238 |

旧未归一化 LongCat 输出目录已删除。其结果为 GT `CAcc 0.6725 / WER 0.5150`、Dream `CAcc 0.6737 / WER 0.5148`，仅保留该数值用于解释历史差异。修复后 GT 的 CAcc 提升约 0.0059、WER 降低约 0.0134，说明旧幅度错误确实影响了识别；Dream 与 GT 的差距很小，当前主要瓶颈是模型本身和 CFM/声学解码链路。UTMOS/DNSMOS 不随输入修复同步提升，质量指标和 ASR 需要分别解读。

指标文件位于各推理目录的 `eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json` 和 `eval_ascend/urgent2026/urgent2026_metrics.json`；token 对齐结果为 Dream 目录下 `token_accuracy_vs_gt.json`。
