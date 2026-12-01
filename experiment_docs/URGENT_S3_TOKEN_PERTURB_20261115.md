# URGENT S3 token 扰动对照（2026-11-15）

基于 S3 22 层、最长 10s、20k+40k（累计 60k）CFM：

- CFM checkpoint：`../runs/cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111/model_60000.pt`
- CFM 配置：`../runs/gt_s3_cfm_inference_20261115.yaml`
- 输入：URGENT 2026 Track-1 nonblind noisy，1023 条
- CFM Euler 8 步，CFG strength 0.5，`token_and_noisy`，seed 0
- 单机 4 NPU，官方 clean 音频只用于生成基准 S3 token；noisy Mel 条件保持不变

## 任务

| 对照 | token 处理 | VC job | 输出 |
|---|---|---|---|
| shuffle | 每个 10s 窗口独立随机打乱 clean S3 token 顺序，保留 token 多重集合 | `job-179479891611693155744-chenguanyu` | `runs/inference_urgent26_s3_gt_shuffle_60k_20261115` |
| random | 每个窗口生成同长度、4096 词表范围内的随机 token | `job-179479891611587245152-chenguanyu` | `runs/inference_urgent26_s3_gt_random_60k_20261115` |

随机种子为 20261115，按 worker 和文件序号派生，结果可复现。推理脚本会保存每个窗口的 token JSON 和 summary；任务完成后用统一 URGENT DNSMOS/UTMOS/NISQA 与 OWSM CAcc/WER/CER 评测。

## 评测任务

- shuffle quality：`job-179480031570362643939-chenguanyu`
- shuffle ASR：`job-179480031542263842299-chenguanyu`
- random quality：`job-179480031551027194480-chenguanyu`
- random ASR：`job-179480031551098480896-chenguanyu`

## 结果

| token 条件 | DNSMOS OVRL | UTMOS | NISQA MOS | CAcc | WER | CER |
|---|---:|---:|---:|---:|---:|---:|
| clean GT S3（基准） | 2.983 | 2.204 | 3.356 | 0.9120 | 0.1684 | 0.0880 |
| clean S3 时间 shuffle | 1.975 | 1.284 | 1.932 | 0.0706 | 1.0096 | 0.9294 |
| 同形状随机 S3 token | 1.971 | 1.288 | 1.951 | 0.0861 | 0.9771 | 0.9139 |

完整指标位于两组输出目录的 `eval_ascend/` 下。shuffle 和 random 都保持相同 noisy Mel 条件，因此性能崩溃来自语义 token 被破坏，而不是 CFM 条件或声码器路径变化。
