# 当前模型结构、实验与代码入口

更新日期：2026-12-03。项目输入退化语音，生成增强Mel，再用BigVGAN还原24 kHz波形。已训练的声学主线有三类结构、五组近期实验；Dream/Native离散语义模型是可单独训练、再与CFM级联的前端。新增G2P音素条件已接通原CFM训练入口，全量训练缓存尚未生成，尚未正式训练，见[G2P训练说明](G2P_CFM_TRAINING.md)。

2026-12-01起，Native Audio DLM＋CFM联合模型和冻结OmniASR-CTC＋CFM的共享入口使用`enhance_joint_cfm`。它们不逐层交换隐状态，因此不称为Transfusion。

## 三类声学结构

记`B`为batch大小、`S`为有效语义序列长度、`T`为Mel长度。

| 结构 | 语义输入及映射 | 训练部分 / 损失 |
|---|---|---|
| 离散token CFM | S3或LongCat的`[B,S]`整数ID → embedding → `[B,S,512]` | embedding、文本卷积和22层CFM；flow matching loss。tokenizer冻结 |
| Native Audio DLM＋CFM联合模型 | Native最后一层的目标位置`[B,S,768]` → LayerNorm → Linear(768,768) → GELU → Linear(768,512) | Native、投影和CFM；semantic CE＋CFM loss，各权重1.0；CFM梯度沿latent回到Native。Whisper冻结 |
| 冻结OmniASR-CTC＋CFM | noisy音频 → CTC encoder最后层`[B,S,1024]` → LayerNorm → Linear(1024,768) → GELU → Linear(768,512) | 仅投影和CFM；flow matching loss。CTC encoder及其分类头全冻结，分类logits不作为CFM输入 |

Native语义主干是19层、hidden768、12个Q heads/4个KV heads、FFN3008的约162M模型。只截取最后一层的目标token位置，前面的condition prefix hidden不传给CFM；这不等于阻断CFM损失经Native回传到可训练条件模块。

三条路径共用SenSE的声学布局：

```text
语义条件 [B,S,512]
  → prefix padding到T + 文本位置处理/4层ConvNeXt
  → [B,T,512]

flow x_t [B,T,100] + clean_cond [B,T,100]
                   + noisy Mel [B,T,100] + semantic [B,T,512]
  → 在最后一维concat成 [B,T,812]
  → Linear到 [B,T,1024]
  → 22层DiT（16 heads；双向attention；原有时间编码/AdaLN）
  → 预测velocity [B,T,100]
  → ODE采样得到Mel → BigVGAN → 24 kHz波形
```

这里`clean_cond`在增强配方中全部遮蔽，训练目标clean Mel不会直接泄漏到条件中。DiT不是自回归逐token解码器。连续latent只替换离散embedding入口，没有另造一套声学主干。

**当前冻结范围有一项额外差异：**Native/CTC构造器调用`self.acoustic.text_embed.requires_grad_(False)`，冻结了整个`TextEmbedding`模块，包含仍参与前向的4层ConvNeXt，而不只是未使用的查表矩阵。投影层和DiT其余部分可训练，输入梯度仍可穿过冻结卷积。这是当前源码的实际行为，不能描述成与离散CFM完全相同的可训练参数集合；影响尚未通过消融量化，本次结构整理不改变它。

S3输入16 kHz，4096码本，约50 Hz；LongCat semantic输入16 kHz，8192码本，约16.67 Hz；embedding表另有padding/null槽位。CFM Mel为24 kHz、100 bins、hop256，即93.75 Hz。默认`prefix_pad`将语义序列放在前S个位置并补齐到T，**不等于按真实时间轴插值对齐**。LongCat前端必须使用官方`official_pcm16_float`约定（归一化浮点波形×32767），不能把该倍率施加到CFM Mel或输出波形上。

当前自训CFM的`cond_drop_prob=0.2`同时丢semantic和noisy Mel，推理空条件分支对应`token_and_noisy`。论文FT9k历史模型的`token_only`推理另行登记。

## 近期五组实验的配置入口

| 实验 | 配置（相对仓库根） | 实际训练预算 |
|---|---|---|
| S3 clean token CFM | [S3 22层](../configs/sense_cfm_ascend/emilia_s3_merged_noise_22x1024_10s_20k40k_8npu.yaml) | 8卡×76800帧；20k＋40k，累计60k |
| LongCat official clean token CFM | [LongCat clean](../configs/sense_cfm_ascend/emilia_longcat_official_22x1024_10s_20k40k_8npu.yaml) | 8卡×76800帧；20k＋40k，累计60k |
| LongCat official noisy token CFM | [LongCat noisy](../configs/sense_cfm_ascend/emilia_longcat_noisy_official_22x1024_10s_40k80k_4npu.yaml) | 4卡×76800帧；40k＋80k，累计120k；直接提noisy token |
| Native联合CE＋CFM | [阶段1](../configs/transfusion/native_latent_cfm_joint_20k40k_stage1.yaml)、[阶段2](../configs/transfusion/native_latent_cfm_joint_20k40k_stage2.yaml) | 历史8卡×38400帧；累计60k，只有标准名义量的一半 |
| OmniASR-CTC canonical＋CFM | [阶段1](../configs/transfusion/ctc_latent_cfm_20k40k_stage1.yaml)、[阶段2](../configs/transfusion/ctc_latent_cfm_20k40k_stage2.yaml) | 8卡×76800帧；20k＋40k，累计60k |

独立CFM的学习率为7.5e-5→1.5e-5，Native/CTC入口为1e-4→1.5e-5；warmup为5000→0。全部使用10s上限及balanced→hard在线退化。数据量、历史差异和有效帧数见[数据与训练量说明](DATA_RECIPE.md)；不能仅按配置名判断实验是否等量。

Native joint仍继承`native_latent_cfm_cfm_only_*`，后者继承Qwen公共配置。CFM-only实验已取消，但这些基础YAML仍是加载配置必需的依赖。现有Native半预算配置供复现；新等量实验必须显式设置并核验76800，不能复用旧结果冒充等量基线。

## 代码目录与运行入口

| 目录/入口 | 用途 |
|---|---|
| `train.py`、`enhance_dream/` | Dream LoRA、独立Native Audio DLM、语义条件编码、tokenizer和CFM解码接口 |
| `enhance_cfm/` | 独立S3、LongCat clean/noisy、G2P音素条件CFM训练 |
| `enhance_cfm/g2p.py`、`g2p_data.py`、`g2p_corpus.py` | G2P＋CFM训练分支：Melo音素/声调/语言ID→512维，保留原DiT；完整≤10s转录配noisy Mel，支持分桶、CFG、EMA及URGENT200，见[训练配置](../configs/sense_cfm_ascend/g2p_22x1024_10s_20k40k_8npu.yaml) |
| `enhance_cfm/melo_phonemes.py`、`phoneme_condition.py` | G2P离线前端及基础embedding；当前唯一前端策略为[configs/phonemes/g2p.yaml](../configs/phonemes/g2p.yaml)，见[使用说明](MELO_PHONEME_FRONTEND.md) |
| `enhance_cfm/phonemes.py` | 保留早期工具与历史实现；早期前端配置已删除，当前训练不路由到该实现，历史复现使用Git快照d32a4df |
| `enhance_joint_cfm/continuous_latent_cfm.py` | Native最后一层预测位置latent，768→768→512，CE＋CFM联合训练 |
| `enhance_joint_cfm/ctc_latent_cfm.py` | 冻结CTC最后一层latent，1024→768→512，训练投影和CFM |
| `enhance_joint_cfm/train.py`、`inference.py` | 连续条件CFM共用训练、推理入口 |
| `enhance_joint_cfm/model.py`、`layers.py` | 模型工厂及历史Transfusion兼容实现 |
| `enhance_ar/` | Native自回归语义模型 |
| `third_party/sense/` | 共用SenSE CFM/DiT |
| `online_degrade_pairs/` | 数据读取、在线退化 |
| `evaluation/`、`urgent_validation/` | 质量/ASR评测、固定URGENT200每10k步验证 |
| `gse_baseline/` | 外部基线适配 |

新命令使用`python -m enhance_joint_cfm.train`和`python -m enhance_joint_cfm.inference`。`enhance_transfusion`只是一条指向新目录的相对符号链接，没有第二套实现；它保证历史命令、已有进程及保存的代码引用继续可用。

2026-12-01的连续条件包重命名只调整Python包名和引用，没有修改模型计算、checkpoint键、配置继承或采样参数。现有Native/CTC配置仍在`configs/transfusion/`，避免把目录整理和配置迁移混在一起；新配置入口见[模型配置目录](MODEL_AND_DATA_CATALOG_20261130.md)。

LongCat rate-matched实验已退役，当前近期主线为S3 clean、LongCat clean、LongCat noisy、Native joint、CTC canonical五组。通用`rate_matched`对齐算子仍可读取历史配置，但没有活动的LongCat rate-matched实验或补测。

| 任务 | 入口 |
|---|---|
| 独立S3/LongCat CFM训练 | `python -m enhance_cfm.train --config <yaml> --step-plan 20k_40k --output <新目录>`，在单机多卡launcher内执行 |
| G2P＋CFM训练 | 同一训练入口；先构建Emilia整句音素缓存，配置为`configs/sense_cfm_ascend/g2p_22x1024_10s_20k40k_8npu.yaml`，见[准备与启动](G2P_CFM_TRAINING.md) |
| Native/CTC训练 | `python -m enhance_joint_cfm.train --config <阶段yaml> --step-plan 20k_40k`；二阶段控制器仍为`scripts/train_transfusion_two_stage.py`，显式传入阶段配置 |
| Dream/独立Native离散DLM训练 | `train.py`；Native S3示例`configs/train_varlen_s3_sense_16k_whisper_lw_native162m_stage{1,2}.yaml` |
| Dream＋CFM离散级联推理 | `enhance_dream/inference.py`；LongCat封装`scripts/infer_dream_longcat_cfm.py` |
| clean GT / noisy token CFM诊断 | `scripts/infer_urgent_gt_token_cfm_4npu.py`、`scripts/infer_longcat_cfm.py` |
| 连续latent推理 | `python -m enhance_joint_cfm.inference` |
| 每10k更新的真实生成验证 | `urgent_validation/`；[固定URGENT200协议](URGENT200_VALIDATION.md) |
| 实验输出、已完成指标和历史快照 | [实验资产总览](../experiment_docs/PROJECT_INVENTORY_20261130.md)、`experiment_docs/`；大文件留在`runs/` |

Dream7B LoRA预测离散S3/LongCat后再交给CFM，与Native连续latent联合训练是不同系统。独立Native DLM＋离散S3 CFM级联也单独记名。保留的cold/hot CFM、Bridge和legacy-input热启动配置有不同初始化、ODE起点和noisy条件，不合并成一套配置。

## 本地依赖与已知边界

运行环境和挂载见[Ascend镜像说明](../docker/README.ascend.md)、[本地路径](LOCAL_PATHS.md)和根目录[AGENTS.md](../AGENTS.md)。源码、配置、固定验证清单和实验记录纳入Git；数据、checkpoint、运行日志、下载的外部模型仓库保存在本地。配置中的绝对路径需要按部署机器调整。

独立CFM的`sense_src`指向相邻`CGY_WORK/code/gse_baseline/SenSE/src`，连续模型和默认推理解码通过`third_party/sense/`加载；复现时应检查实际解析的实现，不能只看目录名。LongCat、Whisper、S3、CTC和BigVGAN权重位置见[下载记录](MODEL_DOWNLOADS.md)。外部基线的适配脚本、环境说明见[基线目录](../gse_baseline/README.md)。

训练loss不是完整生成质量。现有不同推理路径的EMA/model权重、时间网格、幅度处理及Native masking/长度问题均须保留说明，见[生成差异审计](../experiment_docs/CFM_LOSS_GENERATION_AUDIT_20261201.md)。每10k固定验证用于观察生成指标，不能把任务排队视为评测完成。
