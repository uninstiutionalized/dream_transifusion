# URGENT Dream 2 步 + CFM 8 步质量评测（2026-10-22）

> 2026-11-24：本文使用的旧 S3 28 层 CFM 训练目录与 checkpoint 已按用户要求删除。
> 本文保留历史评测结果，以下 CFM checkpoint 路径已不可用；见[删除记录](CFM_EMILIA_ESCUS_TRAFFIC_28X1024_20261018.md)。

## 评测对象

- 测试集：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`
  共 1023 条；ASR 参考标签使用
  `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/data/non_blind`。
- 推理输出：`runs/inference_urgent26_nonblind_dream2_cfm8_20261022/output/`，1023/1023 条 WAV，24 kHz。
- 训练组：Emilia + DNS/DEMAND/ESC-US/Sound-of-Traffic CFM。
- CFM checkpoint：
  `runs/cfm_emilia_escus_traffic_28x1024_20k40k_8npu_20261018/model_60000.pt`。
- Dream checkpoint：
  `runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`。
- 推理配置：Dream masked decode 2 步、CFM NFE 8 步、`cfg_strength=0.5`、
  `cfg_null_mode=token_and_noisy`、CFM seed 0；最长音频 10 秒，超长输入按统一
  10 秒分桶/窗口路径处理。
- 推理不更新优化器，因此学习率、warmup step、`cond_drop_prob` 对评测任务不适用。
  对应 CFM checkpoint 的 Stage 2 训练记录为 LR `1.5e-5`、warmup `0`、
  `cond_drop_prob=0.2`。

## 任务与输出

质量评测使用 `eval-ascend-cann8.2-v2`，单 VC task、1 NPU：

- Job：`job-179266373870021837290-chenguanyu`，状态 `Completed`。
- 结果：`runs/inference_urgent26_nonblind_dream2_cfm8_20261022/output/eval_ascend/`。
- DNSMOS：`_dnsmos.json`；UTMOS：`_utmos.json`；NISQA：`_nisqa.json`。

ASR/CAcc 评测使用 `ascend-espnet-cann8.2`，单 VC task、4 NPU，同一节点运行四个
OWSM 分片：

- Job：`job-179266483359310501278-chenguanyu`，状态 `Completed`，节点
  `szaic-mlops-npu-0007`，运行约 22 分 18 秒。
- 结果：`runs/inference_urgent26_nonblind_dream2_cfm8_20261022/output/eval_ascend/urgent2026/`。
- 汇总：`urgent2026_metrics.json`；逐条结果：`urgent2026_per_utt.csv`。
- ASR 镜像中 `flash_attn` Python 包未安装，日志显示 OWSM 回退到 ESPnet 默认注意力实现；
  该回退只影响 ASR 评测速度，不改变已经生成的 Dream/CFM WAV 或质量评测结果。

## 与已有 URGENT 结果对比

所有行均按同一列定义记录；本实验行使用上面的 1023 条 URGENT 测试集和对应评测脚本。

| 训练组 | checkpoint | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | DNSMOS P808 | UTMOS | NISQA MOS | CAcc | WER | CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Emilia + MLS | 30k | 3.207 | 3.926 | 2.912 | 3.534 | 1.999 | 3.347 | 0.8025 | 0.3318 | 0.1975 |
| Emilia + MLS | 50k | 3.349 | 3.979 | 3.060 | 3.674 | 2.292 | 3.611 | 0.8109 | 0.3237 | 0.1891 |
| Emilia + MLS | 70k | 3.377 | 3.995 | 3.093 | 3.695 | 2.394 | 3.664 | 0.8133 | 0.3199 | 0.1867 |
| Emilia + MLS | 90k（最终） | 3.387 | 4.001 | 3.104 | 3.703 | 2.439 | 3.678 | 0.8132 | 0.3214 | 0.1868 |
| Emilia-only | 30k | 3.226 | 3.933 | 2.932 | 3.556 | 2.021 | 3.359 | 0.8034 | 0.3363 | 0.1966 |
| Emilia-only | 50k | 3.362 | 3.998 | 3.080 | 3.683 | 2.324 | 3.677 | 0.8143 | 0.3170 | 0.1857 |
| Emilia-only | 70k | 3.393 | 4.011 | 3.112 | 3.701 | 2.425 | 3.738 | 0.8146 | 0.3191 | 0.1854 |
| Emilia-only | 80k（当前最终） | 3.399 | 4.013 | 3.118 | 3.705 | 2.454 | 3.752 | 0.8137 | 0.3193 | 0.1863 |
| SenSE 配方复现 | 30k | 3.314 | 4.058 | 3.067 | 3.650 | 2.572 | 3.488 | 0.8053 | 0.3301 | 0.1947 |
| SenSE 配方复现 | 50k | 3.364 | 4.059 | 3.111 | 3.681 | 2.627 | 3.480 | 0.8082 | 0.3281 | 0.1918 |
| SenSE 配方复现 | 70k | 3.366 | 4.053 | 3.110 | 3.683 | 2.624 | 3.430 | 0.8103 | 0.3261 | 0.1897 |
| SenSE 配方复现 | 87.5k（最终） | 3.369 | 4.052 | 3.112 | 3.682 | 2.606 | 3.392 | 0.8108 | 0.3235 | 0.1892 |
| Emilia + DNS/DEMAND/ESC-US/Sound-of-Traffic | 60k | **3.364** | **3.980** | **3.072** | **3.687** | **2.324** | **3.635** | **0.8076** | **0.3261** | **0.1924** |

在这组对比中，新行的 DNSMOS/UTMOS/NISQA 处于已有 50k--70k 结果范围；ASR 指标
接近 SenSE 70k（WER 0.3261），但低于 Emilia-only 50k--80k 的最佳 ASR 结果。
训练数据组成和 CFM 架构不同，表格用于同一 URGENT 测试协议下的横向参考。
