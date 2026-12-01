# 当前模型、数据与实验资产总览

2026-12-01更新：代码目录改为`enhance_joint_cfm/`；LongCat rate-matched已从活动配置、训练输出、推理输出和补测中移除。下列2026-11-30记录为历史库存，最新变更见[退役记录](JOINT_CFM_RENAME_LONGCAT_RETIRE_20261201.md)。

整理日期：2026-11-30。此次只整理现有资产、删除已授权的临时输出及退役配置，未重新训练或评测。
正式实验仍在原位置。运行状态是扫描时快照，不能把旧文档的“已启动”当作当前进度。

项目绝对根目录：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
```

## 从哪里查

| 内容 | 入口 |
|---|---|
| 模型结构、代码入口、冻结关系、语义条件对齐 | [模型与数据目录](../docs/MODEL_AND_DATA_CATALOG_20261130.md) |
| 当前全部配置及extends继承关系 | [CONFIG_INDEX.md](inventory_20261130/CONFIG_INDEX.md) |
| 保留结果目录、checkpoint步数、日志和音频存在情况 | [RESULT_DIRECTORIES.md](inventory_20261130/RESULT_DIRECTORIES.md) |
| 已有质量、ASR各项数字和覆盖条数 | [METRICS.md](inventory_20261130/METRICS.md)、[CSV](inventory_20261130/metrics_index.csv) |
| 删除/保留/权限失败的逐目录记录 | [CLEANUP.md](inventory_20261130/CLEANUP.md) |
| 机器可读完整索引 | [整理后快照](inventory_20261130/inventory_after.json)、[整理前快照](inventory_20261130/inventory.json) |
| 当前试听、loss曲线 | [论文版试听页](../runs/clean_gt_nisqa_examples_20261130/)、[TensorBoard说明](../docs/TENSORBOARD.md) |

扫描范围为本项目`configs/`、`runs/`、`gse_baseline/runs/`。外置数据、上游仓库和权重通过原文档/配置链接登记，没有搬迁或递归清理这些外部目录。
本地Conda、Docker与第三方源码目录不属于临时结果清理范围。
整理后保留117个YAML、主`runs/`下114个一级目录和`gse_baseline/runs/`下4个一级目录；
指标索引合并了160组质量/ASR记录（包括不同数据集、历史版本和诊断，不能当成160个可比模型）。
另有[三组CFM的历史评测JSON配置](../configs/evaluation/urgent_clean_s3_3cfm_20261014.json)，不计入YAML数量。

## 近期训练模型

下表的训练路径相对于项目`runs/`；实际文件可从[目录索引](inventory_20261130/RESULT_DIRECTORIES.md)点击。
“保存到”指存在编号checkpoint，不意味着已对该权重完成评测。

| 模型 | 训练输出目录 | 保存到 / 状态 | 可比性 |
|---|---|---|---|
| S3 CFM，22层/10s | `cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111` | 60k，训练完成 | 8卡20k＋40k；clean S3 teacher forcing |
| LongCat official CFM，22层/10s | `cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111` | 60k，训练完成 | 与S3有效音频帧数相同；官方幅度；clean token |
| LongCat noisy CFM，22层/10s | `cfm_emilia_longcat_noisy_official_22x1024_10s_40k80k_4npu_20261112` | 120k，训练完成 | 4卡40k＋80k；直接提取noisy token；总量接近S3 |
| LongCat rate-matched CFM（已删除） | 原`cfm_emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu_20261119` | 2026-12-01按用户要求退役 | 权重、输出和配置已删除，仅保留文字记录 |
| Native Audio DLM＋原始CFM，CE＋FM | `native_latent_cfm_joint_20k40k/stage1,stage2` | stage2保存55k，扫描日志57,294步，仍在运行 | 冷启动；最后一层latent经768→768→512进入CFM；8×38400，历史半预算 |
| 冻结OmniASR-CTC＋CFM，canonical重训 | `ctc_latent_cfm_20k40k_canonical_20261125/stage1,stage2` | 60k，VC Completed | 冻结1024维CTC，经768中间维投影至512；8×76800，正式等名义量版本 |
| Native CFM-only | `native_latent_cfm_cfm_only_20k40k` | 用户已取消，保留少量历史记录 | 不列作完成基线；其YAML仍是CE＋FM配置的继承基底 |
| 旧CTC半预算版本 | `ctc_latent_cfm_20k40k`、`ctc_latent_cfm_20k40k_restart_20261124` | 历史停止/被canonical重训替代 | 不和新的8×76800版本混合 |
| Dream Transfusion acoustic-only / joint | `transfusion_dream7b_30k60k_10s_npu`、`transfusion_dream7b_joint_from90k_20k40k_20261106` | 历史90k / 60k权重保留；配置退役 | 用户明确不再使用；25个专属YAML与专用launcher已删除 |

Native运行job：`job-179568082242980916737-chenguanyu`；CTC完成job：`job-179560031468207777719-chenguanyu`。
都是单task八卡，CFM训练镜像为`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`；
Native续训来源和节点登记见[续训记录](NATIVE_LATENT_CFM_STAGE2_RESUME_20261126.md)，CTC见[canonical记录](CTC_LATENT_CFM_CANONICAL_20261125.md)。
本次只读状态保存于[vc_status.txt](inventory_20261130/vc_status.txt)，未提交、停止或更改任何任务。

更早的Emilia＋MLS 90k、Emilia-only 90k、SenSE全噪声87.5k、ERT严格质量子集87.5k、
Dream/Native独立语义模型50k→150k、CFM/Bridge冷/热启动等也保留在目录索引中。
旧S3 28层/30s实验已经在11月24日按用户要求删除，本次不恢复。

## 数据和训练量

当前标准clean配方是calibrated DNSMOS OVRL>3.4的Emilia，8,553,229条、23,674.391855小时；
噪声是DNS/DEMAND/ESC-US/Traffic合并，280,101条、701.620229小时；RIR为DNS。
ERT三个指标交集是另一个子集：本地匹配2,740,031条、7,753.975732小时，不等于全部Emilia。

训练库存可含30s片段，但采样时最长10s随机裁剪。按时长排序动态组成batch，padding到当次batch最长，
每卡76800 Mel帧是含padding预算。8卡20k＋40k累计60k与4卡40k＋80k累计120k名义总量相同。
Native当前38400帧、rate-matched LongCat的4卡60k必须单独标明较少训练量；具体有效帧数、学习率和数据入口见[配置目录](../docs/MODEL_AND_DATA_CATALOG_20261130.md)。

## 近期URGENT结果入口

数据为URGENT2026 track1 nonblind 1023对。noisy绝对目录为：
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`；
clean为同级`nonblind_with_label/simulation_non_blind/clean/0`。

| 系统/条件 | 推理输出（相对项目根） | 权重/参数与评测记录 |
|---|---|---|
| 自训S3 CFM60k＋Dream两步 | `runs/inference_urgent26_aligned10s_dream_s3_60k_20261115` | Dream LoRA150k＋S3 CFM `model_60000.pt`；Dream2/CFM8，10s/1s，CFG0.5 |
| 自训S3 CFM60k＋fresh Clean GT | `runs/inference_urgent26_s3_cfm60k_clean_gt_fixed_20261129` | 同CFM；clean token直接输入，CFM8、CFG0.5；[全量重测记录](S3_CFM60K_CLEAN_GT_FIXED_20261129.md) |
| 论文FT9k＋Dream两步 | `runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_legacy_s2_cfg_token_only` | Dream LoRA150k＋论文FT9k；CFM8、token-only CFG0.5；[论文checkpoint审计](TIMUSE_PAPER_CHECKPOINT_AUDIT_20261129.md) |
| 论文FT9k＋修正幅度Clean GT | `gse_baseline/runs/gse_baseline_urgent/timuse_paper_ft9k_clean_s3_raw_gain_20261129` | FT9k；CFM8、token-only CFG0.5；保留noisy原幅度；[修复记录](TIMUSE_PAPER_GT_S3_RAW_GAIN_20261129.md) |
| LongCat official＋Dream/GT | `runs/inference_urgent26_normpeak10s_dream_longcat_60k_20261115`、`runs/inference_urgent26_normpeak10s_gt_longcat_60k_20261115` | 官方幅度；Dream用LongCat语义LoRA37.5k，CFM60k；Dream2/CFM8；各自元信息记录增益和切块 |
| LongCat noisy | `runs/inference_urgent26_nonblind_longcat_noisy_cfm120k_20261118` | noisy token直接提取；CFM EMA120k、8步、CFG0.5；[评测记录](URGENT_LONGCAT_NOISY_CFM120K_EVAL_20261118.md) |
| LongCat rate-matched Dream/GT（输出已删除） | 原`runs/inference_urgent26_nonblind_{cfm,gt}_longcat_rate_matched_22layer_10s_60k_20261123` | 仅保留[历史指标](URGENT_LONGCAT_RATE_MATCHED_20261123.md) |
| 独立Native150k＋S3 CFM60k级联 | `runs/inference_urgent26_native150k_s3_cfm60k_20261124` | Native2/CFM8；不是正在训练的连续latent联合模型；[记录](URGENT_NATIVE150K_S3_CFM60K_20261124.md) |
| S3/LongCat条件消融与train500 | `runs/inference_urgent26_s3_gt_{shuffle,random}_60k_20261115`、`runs/inference_urgent26_random_longcat_token_cfm60k_20261119`、`runs/diagnostic_train500_*` | 正式诊断保留；noisy Mel shuffle目录存在不能推断完整指标已齐全 |

完整九项指标与源文件、条数见[指标总索引](inventory_20261130/METRICS.md)。以下四行用于最常用的成对比较，均已存在1023条质量和ASR记录：

| CFM / 条件 | SIG | BAK | OVRL | P808 | UTMOS | NISQA | CAcc | WER | CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 自训60k / Dream2 | 3.363 | 3.984 | 3.074 | 3.691 | 2.359 | 3.698 | 0.8097 | 0.3262 | 0.1903 |
| 自训60k / fresh Clean GT | 3.321 | 3.881 | 2.986 | 3.641 | 2.202 | 3.356 | 0.9109 | 0.1709 | 0.0891 |
| 论文FT9k / Dream2 | 3.477 | 4.093 | 3.225 | 3.766 | 2.918 | 4.042 | 0.8061 | 0.3317 | 0.1939 |
| 论文FT9k / 修正幅度Clean GT | 3.441 | 4.013 | 3.149 | 3.688 | 2.637 | 3.521 | 0.9187 | 0.1567 | 0.0813 |

这些是系统结果，不能只归因于checkpoint：论文使用token-only空条件，自训使用token-and-noisy；论文历史Dream结果来自CUDA，GT补测来自NPU。
旧GT结果保留为历史记录并标明被哪组替代。clean oracle和仅输入noisy的系统必须分组比较。
指标目录通常为`eval_ascend/`（历史论文Dream为`eval/`），包含`_dnsmos.json`、`_utmos.json`、`_nisqa.json`和`urgent2026/urgent2026_metrics.json`。

## 外部基线和流式测试

外部基线代码、权重和结果入口为项目内`gse_baseline/`；历史共享SenSE库在相邻`CGY_WORK/code/gse_baseline/SenSE`，
本次不移动已有依赖。外部离线已汇总GAP-URGENet、BSRNN-Flow、Metis-SE、NVIDIA RE-USE、Real-time RE-USE、SEMamba、RT-SEMamba KD1/KD8：
[已有完整表](../gse_baseline/runs/gse_baseline_urgent/all_baseline_metrics.md)。AnyEnhance等只有代码/下载记录、没有完整指标的模型不冒充已评测。

100ms增量测试单独位于
`gse_baseline/runs/gse_baseline_urgent_streaming_100ms/urgent1023_local0123_20261129`，
Stream.FM、Real-time RE-USE、RT-SEMamba KD1/KD8使用有状态流式输入，前端DSP保留CPU、网络在NPU。
这是新流式测试，不是旧RT-SEMamba的2s独立切块结果。运行组及逐模型状态见该目录`status.json`、`progress.json`、`completion_check.json`；
完整配置、checkpoint、Euler步数和环境见[流式记录](GSE_STREAMING_URGENT1023_20261129.md)。扫描时仍有本地进程运行，本次不干预，也不把推理进度写成质量/ASR完成。

## 清理及保留原则

- 临时smoke、流水线/固定桶性能测试、profiler及失败启动输出按逐目录清单处理，先保存小型配置、结果和日志尾部。
- 数据manifest/duration index、正式checkpoint、完整评测、train500、BigVGAN/LongCat/S3/streaming正确性证据、试听和TensorBoard均保留。
- `gse_baseline/runs/smoke`仍包含被历史文档引用的CPU/NPU波形，作为正确性证据保留；正式实验内`python_deps/werkzeug/debug`是代码依赖，也保留。
- `runs/debug_dlm_latent_frameequiv_19200_20261020`仅剩旧`launch.sh`和`launch.log`，目录属于另一用户，当前用户和自有容器root均被共享存储ACL拒绝删除，明确列为权限未完成项。
- Dream Transfusion的25个专属配置及1个launcher按用户追加要求删除；共享代码与历史权重/指标保留。Native/CTC配置不依赖这些已删除文件，其他继承链保持完整。

数量、字节数、每个目录结果及权限原因以[CLEANUP.md](inventory_20261130/CLEANUP.md)和[执行JSON](inventory_20261130/cleanup_result.json)为准。
本次没有commit/push，也没有修改运行中任务的训练参数。
保留的checkpoint加载单测改用内联小配置，消除对已删除Dream Transfusion实验YAML的依赖；模型实现未改动。
整理后的配置继承与当前加载器检查通过，890处新索引文档链接均可访问，相关4项checkpoint加载测试通过。
清理前后对比确认：减少的5个checkpoint均为第1～2步调试产物，减少的指标与元信息也全部位于已登记的临时目录内。
详细核验见[verification.json](inventory_20261130/verification.json)。
