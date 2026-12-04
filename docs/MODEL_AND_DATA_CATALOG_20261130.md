# 模型、代码与数据配置目录（2026-11-30）

2026-12-03新增：G2P＋CFM，整句转录经Melo前端得到音素/声调/语言ID，输入原22层CFM；
另一侧保持noisy Mel。独立配置为[g2p_22x1024_10s_20k40k_8npu.yaml](../configs/sense_cfm_ascend/g2p_22x1024_10s_20k40k_8npu.yaml)，
8卡×76800、20k＋40k；数据严格完整≤10s，正式缓存尚待全量构建，尚未启动训练。
早期自定义音素前端配置删除，S3/LongCat/Native/CTC等配置保留。详见[G2P说明](MELO_PHONEME_FRONTEND.md)。

2026-12-01更新：Native/CTC共享代码已迁至`enhance_joint_cfm/`，旧目录仅保留兼容链接；LongCat rate-matched实验已按用户要求退役，专属配置、权重、推理输出和TensorBoard曲线已删除。当前目录说明见[CODE_LAYOUT.md](CODE_LAYOUT.md)。下方2026-11-30库存索引属于历史快照。

本次整理只建立索引并清理闲置临时输出，不修改模型实现、训练配置、正式实验目录或正在运行的任务。
总入口为[实验资产总览](../experiment_docs/PROJECT_INVENTORY_20261130.md)。
完整 YAML 列表及继承关系见[配置索引](../experiment_docs/inventory_20261130/CONFIG_INDEX.md)，
逐项展开配置见 [inventory.json](../experiment_docs/inventory_20261130/inventory.json)。

这里的“当前配置”指工作区文件；历史实验的实际参数以该实验保存的 config/runtime、命令行和日志为准。
同名 YAML 后来可能改过，不能反推历史训练参数。目录存在也不代表训练、推理和评测都完成。

## 模型和代码结构

| 模型族 | 主要代码 | 配置入口 | 训练/冻结关系及用途 |
|---|---|---|---|
| Dream → 离散 S3 → CFM | `enhance_dream/`、`enhance_dream/sense_flow_decoder.py` | `configs/train_varlen_s3_sense_16k_whisper_lw_lora64_stage1.yaml`、`stage2.yaml` | Dream-7B 主干冻结，训练 LoRA、条件映射及相关可训练层；Whisper/S3 冻结；语义 CE 训练与 CFM 训练分开，推理串联 |
| Dream 语义消融 | `enhance_dream/` | `configs/train_varlen_s3_sense_16k_wavlm_lw_lora{64,128}_stage{1,2}.yaml` 等 | WavLM/Whisper、LoRA rank、S3/WavTokenizer 等历史对照；不等于新的声学模型 |
| Native 独立 Audio DLM / AR | `enhance_dream/native_audio_dlm.py` 及 AR 入口 | `configs/train_varlen_s3_sense_16k_whisper_lw_native162m_stage{1,2}.yaml`；`configs/ar/` | 随机初始化语义模型，预测 S3；与下列连续 latent 联合模型分开登记 |
| Dream → LongCat token | `enhance_dream/` | `configs/train_longcat_semantic_dlm_stage1_8npu_dataequiv.yaml`、`train_longcat_semantic_dlm_stage2.yaml` | 预测 LongCat semantic 离散 token；需使用对应 LoRA checkpoint，不能套用 S3 LoRA |
| S3 CFM，22 层主基线 | `enhance_cfm/train.py`、`third_party/sense/model/backbones/dit.py` | [S3 22层配置](../configs/sense_cfm_ascend/emilia_s3_merged_noise_22x1024_10s_20k40k_8npu.yaml) | 冻结 S3，训练 CFM；clean token teacher forcing；22×1024、16 heads、text_dim=512、4 个文本卷积块 |
| LongCat official clean-token CFM | 上述 CFM + `enhance_cfm/longcat_frontend.py` | [official 配置](../configs/sense_cfm_ascend/emilia_longcat_official_22x1024_10s_20k40k_8npu.yaml) | 冻结 LongCat，训练 CFM；8192 码本，clean token 条件；官方幅度约定 |
| LongCat noisy-token CFM | 同上 | [noisy 配置](../configs/sense_cfm_ascend/emilia_longcat_noisy_official_22x1024_10s_40k80k_4npu.yaml) | 直接提取退化 noisy 音频的 token；不经过 Dream；4卡 40k＋80k |
| Native Audio DLM＋原始 CFM 联合模型 | [continuous_latent_cfm.py](../enhance_joint_cfm/continuous_latent_cfm.py) | `configs/transfusion/native_latent_cfm_joint_20k40k_stage{1,2}.yaml` | 仅取预测位置最后一层 latent，768→768→512；CE＋CFM loss，CFM 梯度回传 Native；CFM 22×1024；不是逐层隐状态交互的 Transfusion |
| 冻结 OmniASR-CTC＋CFM | [ctc_latent_cfm.py](../enhance_joint_cfm/ctc_latent_cfm.py) | `configs/transfusion/ctc_latent_cfm_20k40k_stage{1,2}.yaml` | CTC 50 Hz 最后一层1024维，冻结；1024→768→512 映射与 CFM 可训练；canonical 重训输出单独登记 |
| Dream K/V Transfusion（已退役） | 共享实现仍在 `enhance_joint_cfm/model.py`、`layers.py` | 25个 `configs/transfusion/dream7b_*.yaml` 及专用启动脚本已按用户要求删除 | 历史acoustic-only、joint-from90k等结果保留，退出可启动配置清单；历史实际参数见各次保存的config/runtime |
| CFM / Bridge 历史对照 | `enhance_dream/sense_flow_decoder.py` 及 SenSE 实现 | `configs/sense_cfm_ascend/{coldstart_cfm,coldstart_bridge,hotstart_cfm,hotstart_bridge,legacy_input_hotstart}*` | 随机/预训练初始化、ODE 起点、noisy 条件处理和 Bridge 结构各不相同，保留独立配置 |
| 外部离线/流式基线 | `gse_baseline/` 适配、脚本与结果；部分共享上游库在相邻 `../gse_baseline/` | [来源登记](../experiment_docs/GSE_BASELINE_SOURCES_20261126.md)、[流式约定](GSE_STREAMING_100MS.md) | GAP-URGENet、BSRNN-Flow、Metis-SE、RE-USE、SEMamba/RT-SEMamba、Stream.FM 等；下载状态、可运行与完整评测状态分别记录 |

上述路径以仓库根目录为基准。完整旧语义模型和论文配置可继续查阅
[历史实验登记](../experiment_docs/EXPERIMENT_REGISTRY.md)，其中的历史“运行中”描述不代表今天状态。

### CFM 条件入口和对齐

- 原始 SenSE CFM：S3 4096 类 → 可训练 embedding 的512维条件；LongCat 改为8192类，embedding 表随之增大（实现另含 padding/null 槽位）。
- CFM Mel 为24 kHz、100维、hop256，即93.75 Hz。S3 为50 Hz，LongCat 为约16.67 Hz；它们都不等于 Mel 帧率。
- 当前默认是 `prefix_pad`：语义序列占前面的序列位置，剩余位置补齐；**不是按真实时间轴重采样**。曾使用embedding插值的LongCat rate-matched实验已退役；通用对齐算子保留兼容历史模型。
- 原始输入在特征维 concat：`[x_t:100, clean_cond:100, noisy_mel:100, semantic:512]` → 812维 → 1024维 DiT。这里 clean_cond 通常按增强配方全遮蔽，不能误认为训练时向模型泄漏完整 clean Mel。
- 新 Native/CTC 连续条件替换离散 embedding 查表结果，保留文本位置处理、4层卷积、原始 CFM 输入、时间/AdaLN、DiT 和输出头；默认仍沿用 prefix padding。Native 前面的 condition hidden 不传入 CFM。
- 当前自训22层基线 `cond_drop_prob=0.2` 同时丢语义和 noisy 条件；对应推理为 `token_and_noisy`。论文 FT9k 的历史推理使用 `token_only`，比较时须标明，不能悄悄统一历史数字。

### 当前配置与历史配置的界限

Native joint 配置继承 CFM-only 配置，后者再继承 Qwen prefix 公共配置。因此 CFM-only 实验取消、Qwen 实验退出，并不意味着这些 YAML 可以删除。
旧 S3 28层/30s 实验输出已于2026-11-24按用户要求删除；工作区同名 YAML 目前包含10s限制，不能据此改写旧实验为10s。
旧错误 LongCat 幅度模型、已退役 Native 架构与当前重新实现的模型分开登记；本次不恢复它们。
2026-11-30用户明确不再使用Dream Transfusion，因此删除其25个专属YAML和1个专用launcher。
删除前核对其继承链没有被Native/CTC等保留配置引用；普通Dream离散token训练、Dream＋CFM推理和共享实现均保留。

## 数据配置

| 数据/配方 | 清单与入口 | 条数 / 完整音频时长 | 适用范围 |
|---|---|---|---|
| canonical Emilia clean | [emilia_ovrl340_noise_full.yaml](../configs/data/emilia_ovrl340_noise_full.yaml)、[dataset_registry.yaml](../configs/data/dataset_registry.yaml) | 8,553,229 / 23,674.391855 h | 六语言；calibrated DNSMOS OVRL严格>3.40；库存时长0.5–30s；训练时随机裁至最多10s |
| 合并噪声 | `CGY_WORK/dataset/noise_full_20261015/noise_all_no_esc50.json` | 280,101 / 701.620229 h | DNS＋DEMAND＋ESC-US＋Sound of Traffic；不含ESC-50；各来源语音排除方法见registry，不能声称全部都做过波形VAD |
| DNS RIR | `runs/sense_cfm_data_index/rir_sources_dns_rir.json` | 60,248 / 16.788471 h | 混响采样资源；RIR时长不能当作训练clean语音量 |
| ERT三指标严格交集，本地匹配 | [筛选记录](EMILIA_ERT_QUALITY_SUBSET_20261029.md)；`Emilia_ERT/quality_dnsmos_gt3p4_utmos_gt3_nisqa_gt3_20261029/filelists/` | 2,740,031 / 7,753.975732 h | ERT `dnsmos` OVRL>3.4 且 UTMOS>3 且 NISQA>3；对应87.5k专项复现，不能当成全部canonical Emilia |
| ERT全评分表合格项 | 同一筛选记录的`metrics.scp` | 3,013,988 / 8,485.711843 h | 包括273,957条未匹配本地音频的条目；不能把这个数量作为本地可训练数量 |
| 历史MLS/旧混合配方 | `configs/data/archive/`、[数据历史清单](DATASET_INVENTORY_20261016.md) | MLS登记389,612 / 1,614.289555 h | 历史Emilia＋MLS、旧噪声、旧语言采样；保留用于复现 |
| URGENT2026 nonblind | `CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`；clean在`nonblind_with_label/simulation_non_blind/clean/0` | 1023对 | 正式离线/流式测试；oracle clean token 与 noisy-only 模型分组 |
| train500 同分布诊断 | `runs/diagnostic_train500_*`、[记录](../experiment_docs/TRAIN500_S3_LONGCAT_EVAL_20261118.md) | 500条诊断集，以manifest为准 | 观察训练分布重建；不是smoke，不与URGENT均值混合 |
| codeswitch等历史测试 | `runs/codeswitch_asru2019_timuse` 等 | 见各自manifest | ASR坏例、试听、BigVGAN正确性证据继续保留 |

`CGY_WORK` 的绝对根为 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK`。
条数/时长引用已保存的数据登记和筛选审计，本次没有重新解码数百万音频，也没有重新认证全部音频存在。
`runs/` 中的 `*packed*`、`*durations*`、`sense_cfm_data_index`、`nonvocal_noise_final*` 是正式数据依赖，不是可丢弃的实验缓存。

Emilia与历史MLS训练子集的文件体积、磁盘占用及统计口径见[存储核算记录](../experiment_docs/inventory_20261130/DATA_STORAGE.md)。Emilia目录约620 GB为抽样估算；历史MLS实际训练子集100.129 GB为逐文件分配空间统计，不能代替完整MLS库存大小。

### batch与训练量

canonical采样按源保留时长加权、源内有放回抽样；每65536条窗口按时长排序，按含padding的帧预算组成batch，然后打乱batch和批内顺序。
每卡最多128条，最长10s，padding到当次batch最长样本，不是所有音频固定10s，也不是本次临时切换成固定桶上界。
76800是Mel帧预算，按93.75Hz约为819.2秒/卡/更新的**含padding上限**，不是每卡76800秒、也不是必然达到的有效音频量。

标准8卡×76800×累计60000更新=36,864,000,000名义帧；20k为第一阶段，40k为第二阶段新增，最后累计60k。
4卡要用40k＋80k累计120k才匹配这一名义预算。实际有效音频还受padding、样本上限、采样和重启影响，应读取日志累计值。

| 实验 | 实际卡数×帧预算；累计更新 | 已记录有效Mel帧 | 与S3主基线的关系 |
|---|---|---:|---|
| S3 clean CFM | 8×76800；60k | 34,310,979,946 | 参考 |
| LongCat official clean CFM | 8×76800；60k | 34,310,979,946 | 与S3已记录有效帧完全相同 |
| LongCat noisy CFM | 4×76800；120k | 34,571,698,746 | 名义量相同；有效量约+0.76% |
| Native联合模型 | runtime为8×38400，accumulation=1；目标60k | 仍在训练，见结果快照 | 同步数名义量为参考的一半；属于历史半预算实验 |
| CTC canonical重训 | runtime为8×76800，accumulation=1；60k | 以逐步日志累计音频为准 | 名义预算匹配；旧38400版本单独标记 |

前三行证据是各训练根的`latest.json`；Native/CTC依据保存的`stage2/runtime.json`。
默认学习率也不同：独立S3/LongCat CFM是7.5e-5→1.5e-5，Native/CTC联合入口是1e-4→1.5e-5；warmup均为5000→0，cond_drop_prob=0.2。
因此即使音频量对齐，也不能声称所有优化器设置都一样。

## 评测及正确性证据

完整指标按原始文件列入[结果索引](../experiment_docs/inventory_20261130/METRICS.md)，没有找到的指标留空，不补写推测值。
旧10s/2s离线切块与100ms增量流式、clean oracle与noisy-only、论文FT9k与自训CFM分别标记。
论文GT幅度修复和自训GT fresh-token重测是两项不同审计，见
[论文GT记录](../experiment_docs/TIMUSE_PAPER_GT_S3_RAW_GAIN_20261129.md)和
[自训GT记录](../experiment_docs/S3_CFM60K_CLEAN_GT_FIXED_20261129.md)。

BigVGAN NPU padding、LongCat官方前端一致性、训练/推理token一致性、streaming CPU/NPU一致性等证据保留。
本次只清理已核实闲置的smoke/debug/benchmark/profiler输出；逐目录原因和小型摘要见
[清理记录](../experiment_docs/inventory_20261130/CLEANUP.md)。
