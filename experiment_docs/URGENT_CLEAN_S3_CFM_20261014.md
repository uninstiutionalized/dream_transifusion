# URGENT clean-S3 对照（2026-10-14）

## 目的与设置

在相同 URGENT nonblind 1023 条音频上，将 Dream 2 步预测的 S3 替换为配对 clean 音频
提取的 S3，比较官方 SenSE Base、guxiaoyu Emilia-only CFM 70k 和 SenSE 配方 CFM 70k。
noisy Mel 仍由原始 degraded 音频生成；不使用 clean Mel、不加载 Dream。
这是 oracle 条件诊断，不是可部署的端到端增强结果。

对照为 [同日 Dream 2 步评测](URGENT_70K_TRANSFUSION_30K_20261014.md)。
CFM Euler 8 步、CFG=0.5、null=`token_and_noisy`、sway=-1、每次 decode seed=0；
单卡 batch=1，最长 10 秒、重叠 1 秒、固定 9 秒 hop，尾窗保留真实时长。
逐窗与 noisy 条件匹配 RMS，BigVGAN 24 kHz，输出 PCM16 单声道。
推理的学习率、warmup、训练随机 `cond_drop_prob` 均不适用；CFG 参数在新入口显式固定。

每个 worker 先提取其 shard 的 clean token，然后三组 CFM 共用完全相同的 token。
`clean_s3_shard*.json` 保存逐窗 token、clean/noisy 路径和时长；每组 manifest 保存该文件
SHA256。S3 编码器、CFM 和声码器使用 NPU；S3 log-Mel 复用已有必要 CPU DSP 回退。
不会把完整 S3 编码器迁到 CPU。

## 数据与权重

下面的项目相对路径以
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr` 为根。
数据根为 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1`。

- noisy：数据根下 `nonblind_test_noisy/`，保持历史对照的原始输入。
- clean：数据根下 `nonblind_with_label/simulation_non_blind/clean/0/`。
- 标签包：官方 [Track 1 页面](https://urgent-challenge.github.io/urgent2026/track1/)
  的 [nonblind_with_label.zip](https://drive.google.com/file/d/1lDgJmJkxBsxEV8sF58D9Fyk4aRY7dloV/view)，
  526590863 bytes，2026-10-14 补下载至数据根，ZIP CRC 检查通过。

官方页面明确提供 “non-blind test set with reference audio and labels”。此前服务器的
`nonblind_with_label/` 为空，不能据此判断官方没有配对 clean；本次已补齐并核对。

压缩包 SHA256：`d06d3116fecc1cd248ec5e747b7b54d906ed34b6af52dc041fc2f7b0f8fbd75e`。
全部 1023 个 clean/noisy ID 和时长配对通过；标签包内的 1023 个 noisy 与历史输入
逐文件 SHA256 一致，因此没有更换测试集或使用不同版本的 noisy。

| 名称 | CFM checkpoint | 源训练配置 |
| --- | --- | --- |
| official_base | `/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE/SenSE_Base/SenSE_CFM.safetensors` | 官方未微调 Base；训练超参数不从名称推断 |
| guxiaoyu_emilia_uniform_70k | `runs/cfm_emilia_uniform_30k60k_8npu_20261009/model_70000.pt` | 同目录 resolved_config.yaml；两阶段 LR=7.5e-5/1.5e-5，warmup=5000/0，cond_drop_prob=0.2 |
| sense_emilia_70k | `../SenSE/runs/cfm_emilia_4x_8npu_20261008/resume_10000_keepall_20261009/model_70000.pt` | 同目录 resolved_config.yaml；LR=7.5e-5，warmup=5000，cond_drop_prob=0.2 |

权重使用现有 SenseFlowDecoder 的 EMA 加载逻辑；单个父进程顺序复制权重到节点本地，
保留原扩展名，然后再启动本地四个文件分片 worker，避免多 rank 同时从 NFS 加载。

## 运行与产物

- 入口：`scripts/infer_clean_s3_cfm.py`。
- 权重清单：`configs/evaluation/urgent_clean_s3_3cfm_20261014.json`。
- 输出根：`runs/inference_urgent26_nonblind_cfm_oracle_20261014/`。
- 启动：输出根的 `run_inference.sh smoke`（1 NPU，短/最长/刚超过 10 秒）和
  `run_inference.sh full`（单 task 4 NPU，全量）。
- 三组 WAV：输出根下各名称子目录；推理元数据为 `inference_meta.json`、
  `pairs.json`、`manifest_shard*.jsonl`、`summary_shard*.json`、`shard*.log`。
- 评分：`scripts/run_urgent_quality_single_npu.sh <某组输出目录>`；每组单 task 单 NPU，
  DNSMOS CPU ONNX 8 workers、UTMOS NPU、NISQA NPU batch=8，指标写入
  `eval_ascend/_dnsmos.{json,csv}`、`_utmos.{json,csv}`、`_nisqa.{json,csv}`。

推理镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
评分镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`。
固定 `szaic-mlops-npu-0004`，显式挂载用户 home 到相同绝对路径。

| 用途 | Parent job ID | NPU / CPU / 内存 | 状态 |
| --- | --- | --- | --- |
| 三组 CFM 各 3 条 smoke | `job-179198273232552472761-chenguanyu` | 1 / 8 / 96 GiB | Completed；发现短音频尾部补零与旧入口不同，不纳入正式结果 |
| 修正补齐后的 smoke_v2 | `job-179198297006628231457-chenguanyu` | 1 / 8 / 96 GiB | Completed，3m00s，三组各 3/3 成功 |
| 三组 CFM 全量推理 | `job-179198317864385976460-chenguanyu` | 4 / 32 / 192 GiB | Completed，45m48s，三组各 1023 条 |
| 官方 CFM clean-S3 质量评分 | `job-179198601780983833123-chenguanyu` | 1 / 16 / 96 GiB | Completed，15m27s，三项各 1023 条 |
| Emilia-only 70k clean-S3 质量评分 | `job-179198608228195928316-chenguanyu` | 1 / 16 / 96 GiB | Completed，15m31s，三项各 1023 条 |
| SenSE 配方 70k clean-S3 质量评分 | `job-179198608247131295627-chenguanyu` | 1 / 16 / 96 GiB | Completed，15m33s，三项各 1023 条 |
| CPU/NPU/cached S3 数值核对 | `job-179198644114743890491-chenguanyu` | 1 / 8 / 48 GiB | Completed，54s；缓存与 NPU 重算相同，CPU 存在离散码差异，见下文 |

smoke 样本：`fileid_664`（0.78 s）、`fileid_91`（27.8095 s）、`fileid_213`
（10.00998 s）。五项本地配对校验单元测试通过；全量质量指标见下文。

首次 smoke 的模型计算与设备检查均通过，但最短文件的声码器输出比旧 Dream 路径
少 32 个采样点；新入口已统一调用原 `_fit_restored_length` 补齐每个窗口，重新短测。
初次 smoke 输出保留用于排查，不用于质量比较。

smoke_v2 已核验九个输出均为 24 kHz 单声道 PCM16，长度逐条与 Dream 2 步对照一致。
S3 encoder、CFM transformer 和 BigVGAN 的真实输入均为 NPU；模型参数 FP32，S3
输入特征 FP32、token int64。三组使用相同 token 缓存 SHA256。
NPU 累计峰值 allocated 为 12,198,238,720 bytes（约 11.36 GiB），无 OOM。
最短/最长/边界三个样本合计 6 窗，两个 70k 权重每组约 11.5 秒（不含加载，已预热）；
官方首组含首次 kernel 初始化约 46.5 秒，不作为稳定速度估计。

全量推理已核验三组各 1023 个唯一文件，全部 24 kHz 单声道 PCM16，输出长度与
Dream 2 步对照逐条一致；12 份 shard summary 均为零失败且逐组引用相同 S3 缓存
SHA256。共 1469 窗，各组最慢 shard 的推理时间分别 896.7 / 857.3 / 857.6 秒
（不含 checkpoint 加载）。全量累计 NPU peak allocated 最大约 11.36 GiB。

额外 token 数值核对使用 `scripts/check_clean_s3_token_parity.py`，结果在输出根的
`token_parity_smoke.json`：三个代表性样本共六窗、2080 个 token，正式缓存与重新
在 NPU 提取的 token 完全一致；CPU FP32 提取与 NPU 提取有 32 个 token 不同
（1.54%）。本检查不能宣称 CPU/NPU 离散编码完全等价，也没有测定这些差异对
质量指标的影响。本轮三组 CFM 仍共用相同的 Ascend clean-S3 缓存，比较条件一致。

## 最终质量结果

下表均为相同 1023 条音频上的均值；所有指标越高越好。Dream 行使用之前已完成的
2 步预测 S3 对照，本轮只新增 clean-S3 行。三组均使用上述相同的 CFM 采样与评分设置。

| CFM | S3 来源 | SIG | BAK | OVRL | P808 | UTMOS | NISQA MOS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方 Base，未微调 | Dream 2 步 | 3.407 | 4.090 | 3.162 | 3.679 | 2.855 | 3.684 |
| 官方 Base，未微调 | 配对 clean | 3.355 | 4.035 | 3.086 | 3.616 | 2.610 | 3.338 |
| guxiaoyu Emilia-only 70k | Dream 2 步 | 3.393 | 4.011 | 3.112 | 3.701 | 2.425 | 3.738 |
| guxiaoyu Emilia-only 70k | 配对 clean | 3.359 | 3.925 | 3.037 | 3.655 | 2.266 | 3.387 |
| SenSE 配方 70k | Dream 2 步 | 3.366 | 4.053 | 3.110 | 3.683 | 2.624 | 3.430 |
| SenSE 配方 70k | 配对 clean | 3.319 | 3.993 | 3.036 | 3.623 | 2.427 | 3.107 |

改用相同 clean-S3 后，两组 70k 相对官方的 UTMOS 差距仍然存在：Emilia-only
低 0.344，SenSE 配方低 0.183；两者的 OVRL 都低约 0.049。因此，当前观察到的
落后并不只出现在 Dream 预测 S3 条件下。但不是所有指标都落后：Emilia-only 的
NISQA MOS 比官方高 0.049，P808 高 0.039。

同一 CFM 从 Dream S3 换为 clean S3 后，三组 UTMOS 分别下降
0.246 / 0.159 / 0.197，NISQA MOS 分别下降 0.346 / 0.351 / 0.323。
三组分别有 71.8% / 71.9% / 69.6% 的文件 UTMOS 下降，不能仅用个别异常文件解释均值变化。
这表明本设置下 clean-S3 没有构成这些无参考质量指标的上界；尚不能据此判断
语义正确性、ASR 或人工听感，也未确定下降原因。CPU/NPU token 数值差异的限制见上文。

汇总脚本：[`scripts/summarize_clean_s3_cfm.py`](../scripts/summarize_clean_s3_cfm.py)。
机器可读结果：[`comparison_with_dream2.json`](../runs/inference_urgent26_nonblind_cfm_oracle_20261014/comparison_with_dream2.json)，
包含未舍入均值、逐文件配对差值的均值/中位数/下降比例，以及所有原始输出目录。
已核验全部三组音频格式和长度、共享 token 缓存 SHA256、每项评分恰好覆盖 1023 个
唯一 ID、所有分数有限、CSV 均值与 JSON 一致。三组推理与质量评分均已完成，零失败。
