# LongCat 训练/推理波形幅度一致性审计

## 发现

LongCat 的官方语义输入约定 `normalized float × 32767.0` 已正确实现，但 2026-11-15 前的 Dream/CFM 推理入口没有复现训练数据管线的逐文件峰值归一化。

训练数据在目标采样率重采样后执行 `audio / max(abs(audio))`：Dream 路径为 16 kHz，CFM Mel/semantic 路径为 24 kHz。旧推理直接把原始 URGENT WAV 重采样后送入模型。URGENT 样例的 noisy 峰值可低至约 0.20（约 -14 dB），会改变 LongCat fbank 和 semantic token。

## 修复

- `enhance_dream/inference.py`：Dream 16 kHz 输入和 CFM 24 kHz 条件分别在重采样后、切窗前进行整条音频峰值归一化。
- `scripts/infer_urgent_gt_token_cfm_4npu.py`：clean GT token 按 CFM 训练顺序执行 24 kHz 重采样、峰值归一化、再转 16 kHz LongCat 编码。
- LongCat 官方幅度仍由 tokenizer 内部/统一 wrapper 乘 `32767.0`；CFM Mel 不额外缩放。

## 审计

单 NPU 审计任务：`job-179473485863306601232-chenguanyu`，节点 `szaic-mlops-npu-0006`，状态 Completed。

输出：[runs/longcat_train_infer_waveform_audit_20261115/audit.json](../runs/longcat_train_infer_waveform_audit_20261115/audit.json)

6 条 URGENT 样例（fileid 1、101、509、620、1001、1005）均通过：

- CFM 训练式 clean token 与新 GT 推理 token：逐条完全相同；
- Dream 训练式 noisy token 与新推理输入：逐条完全相同；
- 旧原始幅度推理 token 与新 token 的相同比例为 60.0%～99.4%，不是稳定等价路径。

随后使用修复后的代码重新启动 LongCat GT 和 Dream 两组完整 URGENT 推理，输出目录分别为：

- `runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115`
- `runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115`

两组仍使用 Dream 2 步、CFM Euler 8 步、CFG 0.5、`token_and_noisy`、seed 0、10 秒窗口和 1 秒 overlap。
