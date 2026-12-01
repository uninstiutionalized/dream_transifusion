# URGENT：两组 CFM 70k 与 Transfusion 30k（2026-10-14）

> 2026-11-06：本文的 Qwen3-0.6B Transfusion 实验按用户要求暂不继续，训练结果已删除，
> 其 30k 推理结果目录本次清理前已不存在。相关指标保留为历史记录，不能作为当前可用结果路径；
> 本次清理仅针对 Qwen3-0.6B 实验。详见[近期实验汇总](RECENT_EXPERIMENTS_OVERVIEW_20261106.md)。

## 评测范围与输入

URGENT 2026 Track 1 nonblind，全量 1023 条、约 2.232 小时。输入固定为
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
三个输出均为 1023 条；CFM 各 0 failed，Transfusion 进程退出码为 0，输出 stem 与输入全集一致。
本轮初始质量评分计算 DNSMOS、UTMOS 和 NISQA；ASR/WER/CER/CAcc 后续按
[CAcc 补测记录](URGENT_CACC_EVAL_20261015.md)补齐，原始结果写入各输出目录的
`eval_ascend/urgent2026/`，说话人相似度和人工听评仍未包含。

三组 CFM 另已完成同设置的 [配对 clean-S3 对照](URGENT_CLEAN_S3_CFM_20261014.md)：
使用官方发布的 clean 参考提取 S3，保留原 noisy Mel，结果单独登记，不覆盖本页的 Dream 条件结果。

下文相对路径均以 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr` 为根。
所有推理进程在单个 VC task 内独立按文件分片，单卡 batch 为 1，不使用跨节点通信。

## Checkpoint 与配置

| 实验 | 推理 checkpoint | 训练配置 |
| --- | --- | --- |
| guxiaoyu，Emilia-only 均匀采样 CFM 70k | `runs/cfm_emilia_uniform_30k60k_8npu_20261009/model_70000.pt` | `runs/cfm_emilia_uniform_30k60k_8npu_20261009/resolved_config.yaml` |
| SenSE 配方 CFM 70k | `../SenSE/runs/cfm_emilia_4x_8npu_20261008/resume_10000_keepall_20261009/model_70000.pt` | `../SenSE/runs/cfm_emilia_4x_8npu_20261008/config.yaml`，另见其 `resolved_config.yaml` |
| Transfusion Stage 1 30k | `runs/transfusion_fast_8npu_20261009/stage1/model_30000.pt` | checkpoint 内配置；`configs/transfusion/qwen3_06b_prefix_10s_fast_stage1.yaml` |

两组 CFM 都由同一个 Dream checkpoint 预测 S3：
`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`。
使用 `scripts/run_urgent_cfm_eval_4npu.sh`，Dream legacy masked decoding 2 步、greedy；
CFM Euler 8 NFE，CLI 显式指定 `cfg_strength=0.5`、`cfg_null_mode=token_and_noisy`、
CFM seed 0；最长窗口 10 秒、重叠 1 秒。未使用 clean/oracle S3。

Transfusion 使用 `python -m enhance_joint_cfm.inference`，直接从 noisy 音频生成 S3 并采样 Mel、
BigVGAN 解码；greedy AR，CLI 显式指定 FM 8 步、`cfg_strength=0.5`、10 秒窗口、1 秒重叠，
保留 noisy Mel。CFG null 分支只屏蔽语义 S3 K/V，保留 Whisper/BOS/noisy Mel。
seed 为每个 shard 内的排序索引（0 起），每个 chunk 再加 chunk 索引；这是本轮实际随机数设置，
不等同于跨 shard 唯一的全局文件索引 seed。

推理不运行优化器、warmup 或随机条件丢弃；以下为源训练配置的设定，便于追溯，
并非 checkpoint 时刻衰减后的学习率：

| 源训练 | 学习率 | warmup | cond_drop_prob |
| --- | --- | --- | --- |
| guxiaoyu CFM Stage 1 / Stage 2 | `7.5e-5 / 1.5e-5` | `5000 / 0` | `0.2` |
| SenSE CFM | `7.5e-5` | `5000` | `0.2` |
| Transfusion semantic / acoustic | `5e-5 / 1e-4` | 两者均 `2000` | `0.2`，pred_condition_prob=`0` |

## 输出与原始指标

| 实验 | 推理目录 | 指标目录 |
| --- | --- | --- |
| guxiaoyu CFM 70k | `runs/inference_urgent26_nonblind_cfm_70k_20261014/guxiaoyu_emilia_uniform_70k` | 该目录的 `eval_ascend/` |
| SenSE CFM 70k | `runs/inference_urgent26_nonblind_cfm_70k_20261014/sense_emilia_70k` | 该目录的 `eval_ascend/` |
| Transfusion 30k | `runs/inference_urgent26_nonblind_transfusion_30k_20261014` | 该目录的 `eval_ascend/` |

每个指标目录包含 `_dnsmos.{csv,json}`、`_utmos.{csv,json}`、`_nisqa.{csv,json}`。
CFM 汇总在 `runs/inference_urgent26_nonblind_cfm_70k_20261014/quality_summary.json`。
三组当前结果、官方 CFM 2 步复测及论文/32 步历史参考汇总在
`runs/inference_urgent26_nonblind_cfm_70k_20261014/comparison_with_transfusion30k.json`。
推理元信息位于 CFM 的 `inference_meta.json`、`shard*/summary.json`，以及 Transfusion 的
`shard*/summary.json`、`shard*/manifest.jsonl`、`job_summary.txt`。

采用与 [10 月 12 日对照](URGENT_CFM_CHECKPOINT_EVAL_20261012.md) 相同的质量模型：
DNSMOS CPU ONNX（8 workers，每 worker ORT 线程 1），UTMOS/NISQA 使用 NPU。
只对根目录 1023 条 WAV 建立临时视图，避免递归计入 shard 中的音频副本；NISQA batch=8。

| 模型 | DNSMOS SIG | BAK | OVRL | P808 | UTMOS | NISQA MOS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dream 2 步 + 官方 SenSE Base CFM（未微调，本轮复测） | 3.407 | 4.090 | 3.162 | 3.679 | 2.855 | 3.684 |
| Dream 32 步 + 官方 SenSE Base CFM（未微调，历史实测） | 3.402 | 4.090 | 3.157 | 3.686 | 2.855 | 3.719 |
| 论文 TIMUSE（Dream + FT 9k CFM） | 3.477 | 4.093 | 3.225 | 3.766* | 2.918* | 4.042 |
| guxiaoyu Emilia-only CFM 70k | 3.393 | 4.011 | 3.112 | 3.701 | 2.425 | 3.738 |
| SenSE 配方 CFM 70k | 3.366 | 4.053 | 3.110 | 3.683 | 2.624 | 3.430 |
| Transfusion Stage 1 30k | 3.420 | 3.903 | 3.085 | 3.561 | 2.363 | 3.479 |

官方 32 步和论文行是已有历史结果；官方 2 步行已在本轮重新推理并评分。
论文行的 SIG/BAK/OVRL/NISQA 与
[`gyw论文.pdf`](../icassp_paper/gyw论文.pdf) Table 1/2 一致；带 `*` 的 P808/UTMOS
是同一历史输出的本地评测值，论文未报告。两组 CFM 70k 与 Transfusion 30k
相对官方 **2 步复测**的 OVRL 分别低 `0.050/0.052/0.077`，
相对论文分别低 `0.113/0.115/0.140`。
官方 2 步与两组 CFM 70k 已统一 Dream、采样和评分设置，可以比较 CFM 权重的影响；
论文和 Transfusion 的系统/CFG 设置仍不同，不能将其差距全部归因于 CFM 权重。

两组 CFM 的 OVRL 接近；guxiaoyu 的 NISQA 更高，SenSE 的 UTMOS 更高。
两者用相同 Dream 预测与解码设置，可以对照 CFM 差异。Transfusion 同时更换语义预测器与声学模型，
且仅训练至 Stage 1 30k，是当前 checkpoint 的端到端性能，不能用于隔离 CFM 的影响。
Transfusion 的 SIG 比两个 CFM 高，BAK、OVRL、P808、UTMOS 均更低，
NISQA MOS 介于两者之间；因此目前没有呈现全面超过 CFM 70k 的结果。
相对 guxiaoyu CFM，Transfusion 的 OVRL/UTMOS/NISQA 分别低 `0.027/0.062/0.259`。

同设置历史对照（见 10 月 12 日记录）：Emilia+MLS CFM 70k 的
OVRL/UTMOS/NISQA 为 `3.093/2.394/3.664`；本轮 guxiaoyu Emilia-only 70k
对应高 `0.019/0.031/0.074`。SenSE CFM 50k 为 `3.111/2.627/3.480`，
本轮 70k 的三项变化为 `-0.001/-0.003/-0.050`，没有显示出随步数增加的改善。

## 官方 CFM 与论文参考的来源和设置

两组历史参考均使用同一个 Dream Stage 2 150k checkpoint；每项指标 CSV
均核对了 1023 个唯一文件，与本轮输入文件 ID 全集一致，全部分数有限，均值与 JSON 一致。
历史输出与本轮质量评测来自不同硬件/运行环境，本次仅汇入已有指标。

| 参考 | Dream 解码 | CFM 采样 | CFG null 分支 | CFM 权重 |
| --- | --- | --- | --- | --- |
| 官方 CFM 历史实测 | winner，32 步 | 8 步（历史 pipeline 默认） | 历史默认 `token_and_noisy`，CFG 0.5；summary 未显式记录 null mode | `/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE/SenSE_Base/SenSE_CFM.safetensors` |
| 官方 CFM 本轮复测 | legacy，2 步 | 8 步 | 显式 `token_and_noisy`，CFG 0.5 | 同上，官方未微调权重 |
| 论文 TIMUSE 对应历史实测 | legacy，2 步 | 8 步 | 显式 `token_only`，CFG 0.5 | `../SenSE/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors` |
| 本轮两组 CFM 70k | legacy，2 步 | 8 步 | 显式 `token_and_noisy`，CFG 0.5 | 见上方 checkpoint 表 |

历史两组均为单卡 batch 1、最长窗口 10 秒、重叠 1 秒；summary 中 seed=42，
本轮两组 CFM 的采样 seed=0。官方参考的 Dream 步数/解码策略与当前不同；
论文参考的 null 分支保留 noisy Mel，而当前两组 CFM 的 null 分支同时丢 S3/noisy Mel。
历史行仍作为系统结果参考；下节的官方 2 步复测已与当前两组 CFM 统一设置。

历史输出根为
`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/`：

- 官方 Base：`cfm_pretrained_winner/`。
- 论文 TIMUSE：`cfm_clean24k_ft_legacy_s2_cfg_token_only/`。

各目录的 `summary.json` 记录推理配置，`eval/_dnsmos.{json,csv}`、
`eval/_utmos.{json,csv}`、`eval/_nisqa.{json,csv}` 是本表的原始指标来源。
历史 summary 内保留原机器路径作为溯源信息；当前权重路径见上表。
源训练配置见 [实验登记](EXPERIMENT_REGISTRY.md)：官方 Base 来自 ASLP-lab/SenSE，
论文对应 CFM 从 Base 做 enhancement FT，LR `1e-5`、warmup `1000`、
`cond_drop_prob=0`，取第 9000 update。论文另报告 CAcc `80.61`、SpkSim `0.640`；
本轮三组尚未测这两项。

## 官方 CFM：Dream 2 步统一设置复测

用户要求将官方未微调 CFM 也接 Dream 2 步重新评测。沿用上方同一个 Dream
150k checkpoint、URGENT 全量 1023 条输入和两组 CFM 70k 的推理/质量评测代码，
仅将 CFM 权重改为官方 `SenSE_Base/SenSE_CFM.safetensors`。
参数为 Dream legacy 2 步、greedy、CFM Euler 8 步、CFG `0.5`、
`null=token_and_noisy`、CFM seed `0`、Dream seed `42`、10 秒窗口/1 秒重叠，
每卡 batch=1，单 task 4 NPU。纯推理不使用学习率、warmup 或训练条件丢弃概率。

新输出：`runs/inference_urgent26_nonblind_official_cfm_dream2_20261014/`；
启动脚本为该目录的 `run_inference.sh`，评分脚本为 `run_quality.sh`，
三项指标已写入 `eval_ascend/_dnsmos.{json,csv}`、`_utmos.{json,csv}`、
`_nisqa.{json,csv}`。评分沿用 CPU ONNX DNSMOS（8 workers）、
NPU UTMOS 和 NISQA（batch=8），只评根目录 WAV，不含 shard 或 smoke 副本。
启动器复制官方权重到节点本地时保留 `.safetensors` 后缀，保证选择正确的加载器；
没有修改模型计算或训练配置。

| 用途 | Parent job ID | 节点 | NPU / CPU / 内存 | 状态 |
| --- | --- | --- | --- | --- |
| 官方权重单文件加载/推理检查 | `job-179197718188026938939-chenguanyu` | `szaic-mlops-npu-0004` | 1 / 8 / 96 GiB | Completed，3m19s，1 processed / 0 failed |
| 官方 CFM + Dream 2 步全量推理 | `job-179197744691670191042-chenguanyu` | `szaic-mlops-npu-0004` | 4 / 40 / 384 GiB | Completed，23m04s，1023 processed / 0 failed |
| 官方 CFM + Dream 2 步质量评分 | `job-179197890986782845870-chenguanyu` | `szaic-mlops-npu-0004` | 1 / 16 / 96 GiB | Completed，15m26s，三项完整 |

推理使用 `ascend-cfm-cann8.2-torch2.6` 镜像，评分使用
`eval-ascend-cann8.2-v2` 镜像（完整镜像前缀同下表）；固定同一节点、单 task，
显式挂载用户 home 到容器相同绝对路径。已核验 1023 条根目录 WAV 与输入 ID 全集一致，
全部为非空 24 kHz 单声道音频，逐条长度与 guxiaoyu CFM 70k 输出完全一致。
每项质量指标 CSV 均有 1023 个唯一文件，分数全部有限，均值与汇总 JSON 一致。
本轮汇总另存 `runs/inference_urgent26_nonblind_official_cfm_dream2_20261014/quality_summary.json`。

相对历史官方 32 步，2 步复测的 SIG/BAK/OVRL/P808/UTMOS/NISQA 变化分别为
`+0.005/0.000/+0.005/-0.007/0.000/-0.035`。两次还涉及 winner/legacy 策略和
硬件/评分环境差异，因此这组变化不能解释为纯步数消融。
但在统一为 Dream 2 步后，官方 CFM 的 OVRL 仍比两组 70k 高 `0.050/0.052`，
UTMOS 高 `0.430/0.231`，所以这两项差距不能用之前的 Dream 32 步设置解释。
guxiaoyu 70k 的 NISQA 比官方 2 步高 `0.054`，P808 高 `0.022`，
说明两组指标存在取舍，不能说官方 CFM 在所有质量指标上都更好。

## 作业记录

分区均为 `pdgpu-sjtu-ai`；显式将用户 home 挂载到容器相同绝对路径。
推理镜像为 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`；
质量镜像为 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`。
task ID 均为 parent job ID 加 `-master-0`。

| 用途 | Parent job ID | 节点 | NPU / CPU / 内存 | 状态 |
| --- | --- | --- | --- | --- |
| 两个 CFM 顺序推理 | `job-179196260459836170396-chenguanyu` | `szaic-mlops-npu-0004` | 4 / 40 / 384 GiB | Completed，49m36s |
| Transfusion 端到端推理 | `job-179196278353423092038-chenguanyu` | `szaic-mlops-npu-0003` | 4 / 40 / 384 GiB | Completed，3h23m19s |
| 质量镜像路径/NPU 检查 | `job-179196572497325637182-chenguanyu` | `szaic-mlops-npu-0003` | 1 / 8 / 48 GiB | Completed |
| 两组 CFM 质量评分 | `job-179196583395859375466-chenguanyu` | `szaic-mlops-npu-0004` | 4 / 32 / 256 GiB | Completed，28m46s；实际两个 metric worker |
| Transfusion 质量评分 | `job-179197526630181685357-chenguanyu` | `szaic-mlops-npu-0004` | 1 / 16 / 96 GiB | Completed，15m27s；三项完整 |

两次初始 CFM 提交 `job-179196235838319175230-chenguanyu`、
`job-179196244367138751663-chenguanyu` 的 SenSE 路径拼写错误，已取消；正式结果来自上表作业。

Transfusion 评分命令固化于
`runs/inference_urgent26_nonblind_transfusion_30k_20261014/run_quality.sh`。
DNSMOS 在 CPU 后台评分，UTMOS 与 NISQA 顺序使用同一 NPU；此评测没有训练学习率、
warmup、cond_drop_prob 或优化器目标步数，目标为全量 1023 条评分。

## Transfusion 推理检查

四个 shard 的实际 Whisper、semantic、acoustic 与 vocoder 输入都在各自 NPU。
三个模型的输出均为非空 24 kHz 单声道 WAV，输出与输入时长最大差异小于 0.1 毫秒。
三组模型的全部指标均已核对 CSV：每项恰好覆盖 1023 个唯一文件，逐文件分数全部有限；
DNSMOS 的 Average 行不计入样本数，汇总 JSON 与逐文件均值一致。
Transfusion 输出总计 1023 条，1469 个 chunk；其中 136 个 chunk 触及语义生成 token 上限（9.26%），
涉及 133 条音频。所有这些音频仍正常输出并计入全量评测，没有剔除。

此前进度说明曾把 shard2 较慢归因于长音频分布；最终清单不支持该归因：四个 shard
原始音频分别约 2039、1981、2046、1969 秒，差异很小。shard2 的中位 AR 每 token
耗时约 0.1054 秒，其余约 0.060 秒；设备/运行时差异的具体原因尚未定位，本次未修改推理计算。
