# URGENT LongCat 修复版推理评测（2026-11-15）

## 结论

旧版 LongCat 推理直接使用原始 URGENT noisy WAV，漏掉了训练数据管线中的“目标采样率重采样后逐文件峰值归一化”。因此旧版指标的计算过程本身没有报错，但输入分布与训练不一致，不能作为该 LongCat 模型的有效比较结果。

修复版统一为：重采样 → 整条音频峰值归一化 → LongCat 16 kHz 输入 → 官方 `×32767.0`。审计任务 `job-179473485863306601232-chenguanyu` 的 6 条跨采样率样例逐 token 通过；Dream 与 clean GT LongCat token 的逐窗口准确率为 39.5835%。

## 运行和评测

- 数据：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`
- clean 配对：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean/0`
- 训练 CFM：`runs/cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111/model_60000.pt`
- Dream checkpoint：`runs/train_longcat_semantic_dlm_stage1_8npu_dataequiv_20261110/checkpoint_step_00037500.pt`
- 推理：Dream 2 步，CFM Euler 8 步，`cfg_strength=0.5`，null=`token_and_noisy`，10 秒窗口、1 秒 overlap、seed 0
- GT 推理 job：`job-179473497922448571310-chenguanyu`
- Dream 推理 job：`job-179473497936020089956-chenguanyu`
- GT 质量 job：`job-179473656890845673840-chenguanyu`
- GT ASR job：`job-179473657987869275264-chenguanyu`
- Dream 质量 job：`job-179473713574480495894-chenguanyu`
- Dream ASR job：`job-179473714600928394810-chenguanyu`

## 修复版指标（1023 条）

| 输入语义 token | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | DNSMOS P808 | UTMOS | NISQA MOS | CAcc | WER | CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean GT LongCat | 3.203 | 3.859 | 2.886 | 3.518 | 1.889 | 3.068 | 0.6784 | 0.5016 | 0.3216 |
| Dream 预测 LongCat | 3.199 | 3.858 | 2.883 | 3.518 | 1.888 | 3.064 | 0.6762 | 0.5049 | 0.3238 |

结果文件分别位于：

- `runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115/eval_ascend/`
- `runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115/eval_ascend/`

旧未归一化输出目录已删除；GT `CAcc=0.6725/WER=0.5150`、Dream `CAcc=0.6737/WER=0.5148` 仅保留在本审计记录中用于解释历史差异，不再作为 LongCat 正式结果。
