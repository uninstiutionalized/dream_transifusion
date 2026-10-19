# URGENT 2026 CFM 结果汇总（最后更新 2026-10-17）

本页汇总 URGENT 2026 Track-1 nonblind 全量 1023 条音频的 CFM 结果。两张表统一使用以下语义生成模型和推理配置：

- Dream checkpoint：`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`
- Dream masked decoding：2 步，`decode_strategy=legacy`，temperature 0，seed 42；所有行均使用该 Dream 生成的 S3 token 作为语义条件
- CFM：Euler，8 NFE，`cfg_strength=0.5`，`cfg_null_mode=token_and_noisy`，seed 0
- 窗口：最长 10 秒，重叠 1 秒
- 输入：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`

表中没有使用 clean-S3 oracle，也没有混入 Dream 32 步的历史结果。质量指标为 1023 条音频的平均值；WER/CER 按全语料编辑计数汇总，`CAcc = 1 - CER`，三者以小数表示。元数据验证的是语义生成来源与配置一致，未对各次推理的逐条 token 序列做哈希比对。

## 当前保留的近期正式记录

近期正式结果只保留以下三组 CFM 复现和统一的官方 Base 对照；所有推理前端都使用同一个 Dream Stage 2 checkpoint 的 **2 步** masked decoding。CFM 推理仍为 Euler 8 NFE、`cfg_strength=0.5`、10 秒窗口/1 秒重叠。专用 smoke 输出已清理，正式训练、正式 URGENT 推理和 Transfusion 输出保留。

| 记录 | CFM 数据管线 | clean / noise | 最终训练步数 | 结果目录 |
| --- | --- | --- | ---: | --- |
| SenSE 配方复现 | SenSE 原始在线数据管线 | Emilia / noise-100h | 87.5k | `runs/inference_urgent26_nonblind_cfm_full_20261015/sense_87500` |
| Emilia-only | Dream-GSR 自有数据管线 | Emilia / 自有 noise | 80k | `runs/inference_urgent26_nonblind_cfm_70k_20261014/guxiaoyu_emilia_uniform_final` |
| Emilia + MLS | Dream-GSR 自有数据管线 | Emilia + MLS / 自有 noise | 90k | `runs/inference_urgent26_nonblind_cfm_eval/emilia_mls_final` |

当前新增的全噪声 Sense 重训仍在运行，单独登记于 [`SENSE_PAPER_FULL_NOISE_20261017.md`](SENSE_PAPER_FULL_NOISE_20261017.md)，不覆盖下面三组已完成结果。

## 表一：官方原始 SenSE CFM 与各训练组最终 checkpoint

“官方原始 SenSE”指官方 `SenSE_CFM.safetensors` 未微调权重，接同一个 Dream 2 步语义条件。三个本地训练组的最终可用 checkpoint 分别是 Emilia+MLS 90k、Emilia-only 80k、SenSE 配方 87.5k；Emilia-only 当前没有 90k 保存文件。

| 模型 | 实际步数 | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | DNSMOS P808 | UTMOS | NISQA MOS | CAcc | WER | CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dream 2 步 + 官方 SenSE CFM Base（未微调） | 约 90k 等效训练量 | 3.407 | 4.090 | 3.162 | 3.679 | 2.855 | 3.684 | 0.8060 | 0.3281 | 0.1940 |
| Emilia + MLS | 90k | 3.387 | 4.001 | 3.104 | 3.703 | 2.439 | 3.678 | 0.8132 | 0.3214 | 0.1868 |
| Emilia-only（均匀采样） | 80k | 3.399 | 4.013 | 3.118 | 3.705 | 2.454 | 3.752 | 0.8137 | 0.3193 | 0.1863 |
| SenSE 配方复现 | 87.5k | 3.369 | 4.052 | 3.112 | 3.682 | 2.606 | 3.392 | 0.8108 | 0.3235 | 0.1892 |

官方 Base 的 ASR/CAcc 已补齐：1023/1023 条，CAcc 未舍入值为 0.8060395881128954（80.60396%），WER 为 0.3281430886779347，CER 为 0.19396041188710453。表一所有行均采用同一 Dream 2 步配置。

## 表二：三个 CFM 训练组的步数曲线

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

## 输出目录

- Emilia + MLS：`runs/inference_urgent26_nonblind_cfm_full_20261015/emilia_mls_30k`；`runs/inference_urgent26_nonblind_cfm_eval/emilia_mls_50k`、`emilia_mls_70k`、`emilia_mls_final`
- Emilia-only：`runs/inference_urgent26_nonblind_cfm_full_20261015/emilia_only_30k`；`runs/inference_urgent26_nonblind_cfm_70k_20261014/guxiaoyu_emilia_uniform_50k`、`guxiaoyu_emilia_uniform_70k`、`guxiaoyu_emilia_uniform_final`
- SenSE 配方：`runs/inference_urgent26_nonblind_cfm_full_20261015/sense_30k`、`sense_70k`、`sense_87500`；`runs/inference_urgent26_nonblind_cfm_eval/sense_50k`
- 官方 Base：`runs/inference_urgent26_nonblind_official_cfm_dream2_20261014`

每个目录的 `eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json` 和 `urgent2026/urgent2026_metrics.json` 是表格的原始来源。

## 官方 Base 的 ASR/CAcc 补测

- Parent job ID：`job-179206507058498439337-chenguanyu`；task：`job-179206507058498439337-chenguanyu-master-0`；Completed，耗时 23 分 11 秒，1023/1023 条。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`；队列：`pdgpu-sjtu-ai`；实际节点：`szaic-mlops-npu-0004`。
- 资源：单 task、4 NPU、32 CPU、256 GiB 内存；每张 NPU 一个 ASR worker，逐条音频解码；共 1023 条。
- ASR 模型：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf`；beam size 5；使用官方 `text` 和 `utt2lang`。
- 本次只对已有增强音频评分；学习率、warmup、训练 `cond_drop_prob` 和训练目标步数均不适用。已有音频使用 Dream 150k checkpoint、Dream 2 步、CFM 8 NFE、`cfg_strength=0.5`。
- CFM 权重：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE/SenSE_Base/SenSE_CFM.safetensors`。
- 评分入口：`ASR_DEVICE_LIST=0,1,2,3 ASR_RESUME=1 bash scripts/run_urgent_asr_4npu.sh runs/inference_urgent26_nonblind_official_cfm_dream2_20261014`。
- 结果目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_nonblind_official_cfm_dream2_20261014/eval_ascend/urgent2026/`。
- 验证：四个 transcript 分片合计 1023 个唯一 ID，与官方 text 的 ID 集合一致；beam size 均为 5；`CAcc + CER = 1`。
