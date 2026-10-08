# Dream-GSR 项目梳理

审阅日期：2026-09-29。范围：当前工作区、`gyw_dev` 分支（`967ab97`）、本地配置、训练记录和评测产物。本次没有重新训练或运行模型推理；下文实验数值来自已有文件。跨机器的绝对路径仅作为历史来源记录，不代表在当前机器可直接使用。

## 1. 项目在解决什么问题

Dream-GSR 是一个**在离散音频 token 空间中进行语音修复的实验框架**：给定受噪声、混响、带宽损失、设备失真或通信丢包影响的语音，预测其 clean speech token，再生成恢复后的波形。Dream 模型还可以接受自然语言修复指令。

目前已形成三类生成模型、两套音频后端和统一的数据退化、训练、推理与评测流程：

| 维度 | 已实现内容 | 用来回答的问题 |
| --- | --- | --- |
| 生成模型 | Dream-7B + LoRA、从零训练的 Native DLM、Native AR | 文本预训练是否有帮助；扩散式与自回归式 token 预测如何比较 |
| 条件编码器 | Mel + WavLM 融合；WavLM-Large 或 Whisper-large-v3 的可学习层加权 | 哪种语音表示更有利于内容和音色保持 |
| 音频后端 | WavTokenizer；S3Tokenizer + SenSE CFM/BigVGAN | 直接声学 token 重建与语义 token 条件重建的差异 |
| 数据策略 | 多语种混合、变长分桶、在线退化 V1/V2、DNSMOS 筛选、辅助 ASR | 数据质量、分布和任务设计对泛化的影响 |
| 推理策略 | legacy / winner / reconsider，少步推理，CFM CFG 对照 | 速度、内容准确度、音质和说话人保持之间的权衡 |

**已经完成的主要工作**包括：打通训练与批量增强；将固定 3 秒扩展到最长 10 秒变长训练；接入 S3/SenSE 和 Whisper；建立两阶段退化训练；实现 SE/ASR 多任务；完成 Native DLM/AR 对照训练；建立 URGENT、AATC、DNS 多维评测和听音样例。

当前可核查到 **19 个训练目录、11 组训练配方**，其中 8 组采用独立 Stage 1/Stage 2 目录。后续各主要配方均保留 50k/150k checkpoint 文件及相应 W&B 步数摘要。完整实验表、来源和结论见 [实验记录](docs/EXPERIMENTS.md)。

## 2. 框架的数据流

```mermaid
flowchart LR
    A[Clean 语音清单] --> B[加权采样与时长分桶]
    B --> C[读音频 / 重采样 / 归一化 / 裁剪]
    C --> D[在线退化 V1 或 V2]
    C --> T[冻结的目标 Tokenizer]
    D --> E[冻结的 WavLM 或 Whisper]
    E --> F[可训练层权重与投影]
    D --> P[可选修复指令]
    F --> G[Dream LoRA / Native DLM / Native AR]
    P --> G
    T --> L[训练监督：Clean tokens]
    G --> L
    G --> H[推理：预测 Clean tokens]
    H --> I[WavTokenizer 解码 或 SenSE CFM + BigVGAN]
    D --> I
    I --> J[24 kHz 恢复语音]
```

图中的 noisy waveform 只作为 SenSE 后端的额外解码条件；WavTokenizer 解码不使用它。旧配方还包含可训练的 Mel 分支和融合 Transformer，16 kHz 的单语义分支配方则只使用层加权和 MLP 投影。

### 三类生成模型

| 模型 | 代码 / 训练入口 | 训练目标与推理特点 |
| --- | --- | --- |
| Dream LoRA | [dream_audio_adapter.py](enhance_dream/dream_audio_adapter.py)、[train.py](train.py) | 加载 Dream-v0-Instruct-7B；拼接指令、连续条件、masked audio tokens；仅在被 mask 的有效目标上计算 CE；使用 Dream 的 shift-logits 对齐 |
| Native DLM | [native_audio_dlm.py](enhance_dream/native_audio_dlm.py)、`train.py` | 随机初始化音频专用主干，RMSNorm/RoPE/GQA/SwiGLU、双向注意力；直接位置预测；没有 Dream 文本词表和指令能力 |
| Native AR | [model.py](enhance_ar/model.py)、[train.py](enhance_ar/train.py) | 随机初始化 causal LLaMA；`BOS + condition + COND_END + clean codes + EOS`；监督全部有效目标及 EOS；使用 KV cache 逐 token 生成 |

Dream 单独训练音频输入 embedding、音频输出 head、自定义边界 token embedding、条件投影与 LoRA，避免更新完整文本 embedding 表。原始文本输出 head 在辅助 ASR 中被复用，保持冻结。

最新 Native 配方使用 hidden size 768、19 层、12 个 attention heads、4 个 KV heads、FFN 3008。名称中的“162M”对应 DLM 主干 **161,592,576** 参数；包括音频输入输出和条件投影后，可训练参数是 **169,466,400**。AR 对照为 **169,467,168**。Dream + Whisper r64 则为 **208,336,928** 可训练参数；它们的完整参数预算并不完全相等。详见实验文档中的参数表。

### 条件表示与音频后端

[condition_encoder.py](enhance_dream/condition_encoder.py) 支持：

- Mel、WavLM、Mel+WavLM，以及通用名称 `semantic` / `mel_semantic`。
- WavLM 的 Hugging Face 权重和 Microsoft `.pt` 权重；Whisper 使用本地 `large-v3.pt`，只加载 encoder。
- WavLM 24 层或 Whisper 32 层输出的 softmax 标量加权。特征提取器冻结，层权重和 `LayerNorm → Linear → GELU → Linear` 投影可训练。
- 条件时间轴可跟随目标 token、固定帧率或语义编码器原生帧率。

`semantic_backbone: spear` 只有抛出 `NotImplementedError` 的占位接口，尚不是可运行模型。

| 后端 | 标签 | 波形解码 | 采样率约定 |
| --- | --- | --- | --- |
| WavTokenizer Large | 4096 类、75 token/s，约 750 token/10 秒 | WavTokenizer decoder | 目标编码和输出 24 kHz；最新条件/退化为 16 kHz |
| S3/SenSE | S3 v1，4096 类、50 token/s，约 500 token/10 秒 | 预测 token + noisy mel → CFM → BigVGAN | S3 内部 16 kHz；最新模型输入 16 kHz；CFM/输出 24 kHz |

统一接口在 [audio_backend.py](enhance_dream/audio_backend.py)，将目标 tokenizer 与 waveform decoder 分开。S3 训练不加载 CFM/BigVGAN，也没有通过声码器反传的波形损失；它们在增强模型训练之外冻结使用。评测中的 fine-tuned/scratch CFM 权重来自外部 SenSE 目录，本仓库记录了调用和对照结果，没有在当前训练入口实现其训练。

WavTokenizer 的最新 16 kHz 实验把 dataloader 的 clean 波形重新采样到 24 kHz 提取标签，因此标签输入不等同于保留原始 24 kHz 高频的 clean 录音。输出采样率不能直接视为训练目标具有原生高频信息。

## 3. 数据与退化工作

### 数据组织与质量筛选

[online_degrade_pairs/](online_degrade_pairs/) 将 clean speech、noise、RIR 三个池独立配置和加权；支持文件清单、指定文件路径以及 Hugging Face parquet source。`samples_per_epoch=1,000,000` 是每轮抽样次数，不是数据去重后的文件总数。

主要数据配方沿以下方向演进：

1. `configs/data/en75_mls25.yaml`：英语组 75%、MLS 非英语组 25%，组内按时长配权重。ESD 含中英文，但归在历史“英语组”中，比例不是逐条识别语言后的精确比例。
2. `en_zh_mls_612.yaml` / `en6_zh1_mls2_with_asr.yaml`：SE 英语组 : AISHELL-3 中文 : MLS = 6 : 1 : 2，ASR 独立采样。
3. `en_zh_mls_612_v2.yaml`：沿用 6:1:2，加入 train split 限定、DNSMOS 筛选、WHAM! train 噪声和 FSD50K 去人声清单；Whisper 及其 Native/WavTokenizer 对照使用这套数据。

数据质量工程已有实际产物：

- 对 **18 个源、2,230,452 条** clean 语音完成 DNSMOS 打分，见 [统计](outputs/dnsmos_clean_speech/summary.json)。
- 筛除非训练 split 后，候选为 **2,208,922 条**；质量筛选后保留 **2,148,082 条 / 6,975.3 小时**，见 [筛选规则和逐源统计](configs/manifests/dnsmos_filtered/README.md)。
- 常规语音要求 `OVRL ≥ 2.5 && SIG ≥ 3.0 && BAK ≥ 3.0`；EARS/SeniorTalk 放宽到 `OVRL ≥ 2.0`。
- Expresso 的 whisper/singing/laughing，以及 DNS Emotional/VocalSet，不套用常规 DNSMOS 门槛，改做时长、有限值、RMS、削波比例和 DC 检查，保留特殊发声的多样性。
- Whisper 配方的运行元数据记录 noise **136,092**、RIR **60,248** 个加载文件；WavLM r64 配方为 noise **121,745**、RIR **60,248**。它们不能继续沿用旧 README 的数据计数。

旧 manifest 曾包含 LibriTTS-R dev/test 和 Expresso 全 read 数据；分桶索引还可能进一步筛掉缺少 duration 的条目，所以需要区分“manifest 条目数”和“实际可采样条目数”。新 clean 筛选明确排除相关 held-out split。新配置中的 FSD50K 去人声文件名本身不表示 train-only，不能把所有噪声源都统称为已隔离测试集。详见 [DATASETS.md](DATASETS.md)。

### 在线退化 V1 → V2

V1 按各效果概率抽样，按物理顺序执行 dynamic EQ、RIR、噪声、麦克风、削波、低通、降采样、codec、packet loss；包括 active-power SNR 混噪、RIR 对齐和响度匹配。退化信息用于生成相应修复指令。

V2 在 [degradation_policy_v2.py](online_degrade_pairs/degradation_policy_v2.py) 中先抽取可序列化场景计划，再由 [audio_degrader_v2.py](online_degrade_pairs/audio_degrader_v2.py) 执行：

| 场景概率 | Stage 1，0→50k | Stage 2，50k→150k |
| --- | ---: | ---: |
| identity | 12% | 8% |
| environmental | 53% | 37% |
| device | 25% | 25% |
| communication | 10% | 22% |
| hard_compound | 0 | 8% |

Stage 2 提高困难噪声和复合失真的比例，困难 packet loss 可到 10%–25%、最多连续 10 个 20 ms 包。16 kHz 版本将带宽与 codec 选项约束在相应采样率范围内。验证计划使用样本信息和 seed 的稳定哈希；**稳定退化计划不等于整个验证过程（采样、mask 等）均已固定**。

V2 与历史 `configs/backup/train_V2_stage1.yaml` 的“V2”不是同一概念：历史名称主要指 WavTokenizer Large v2 权重，当前 V2 指场景化退化策略。详见 [V2_DEGRADATION.md](V2_DEGRADATION.md)。

### 变长与 ASR 多任务

变长训练保留短句，对超过上限的语音裁剪；batch 内补零，同时传递 `valid_lengths → code_lengths → condition/target attention mask → loss mask`。WavLM 配方通常使用 `[3,6,10]` 秒桶，Whisper 新配方为 `[3,4.5,6,7.5,9,10]`。分桶算法已修正为保持配置的数据源边际权重，而不是隐式按文件数增加大数据源权重。

辅助 ASR 已完成 manifest、采样器、prompt 和训练支持：

- 仅 Dream LoRA 支持；默认 20% 样本走 ASR，最长完整句 15 秒，不裁剪。
- SE 标签为 clean audio code；ASR 标签为原始 Dream 文本词表中的转写，默认全 mask。它是混合任务文本 CE，不是对生成波形另加识别损失。
- ASR 英语/MLS/中文或混合池比例为 40%/40%/20%；AISHELL-3 与 ESD 在最后一组内按 4:1。
- GigaSpeech 自带自然噪声，跳过再次退化；其他源复用 SE 退化器。支持 plain/written 两类转写格式。
- 混合 batch 仅对 SE 子批提取音频标签，按样本汇总损失，记录各任务和退化类别的 CE。

来源：[ASR_MANIFESTS.md](ASR_MANIFESTS.md)、[mixed_task_dataset.py](online_degrade_pairs/mixed_task_dataset.py)、[pair_collator.py](online_degrade_pairs/pair_collator.py)、[多任务回归测试](tests/test_mixed_task_training.py)。

## 4. 训练和推理的实现边界

`train.py` 完成配置继承、dataloader、目标编码、模型构造、冻结/LoRA、AdamW、Accelerate 多卡、断点恢复、验证和日志。CLI 覆盖 YAML，未知配置字段会报错。最新两阶段 Dream 配方学习率为 `5e-5 → 1e-5`，Native DLM/AR 为 `2e-4 → 5e-5`；Stage 2 的 150k 是绝对终点，实际新增 100k 步。

已有运行的主流全局 batch 是 16：Dream 为 4 卡 × 每卡 4，Native 为单卡 16，均累积 1 次。DLM mask 通常在 0.15–0.95 之间按 cosine 调度，额外 10% 使用全 mask，支持 random/span/mixed。

训练目录保存 `config.json`、`run_metadata.json`、`parameter_summary.json`、checkpoint 和 W&B 日志。checkpoint 保存可训练参数、优化器状态及 RNG；`latest.pt` 可能只是指向完整 checkpoint 的小文件。`*_inference.pt` 应用于推理，不能直接假定具备继续训练所需的优化器状态。两组早期固定长实验附带 `RECONSTRUCTED.json`，其 config 有重建来源，应单独核对。

统一 DLM 推理入口是 [scripts/infer_batch.py](scripts/infer_batch.py)，核心在 [inference.py](enhance_dream/inference.py)：

- `legacy` 按置信度逐步填充；`winner` 使用熵置信度、提交进度和分段选择；`reconsider` 允许低置信度可见 token 再次变为 mask。
- 变长模型对训练上限内音频按真实长度处理；长音频使用固定 hop 分块和短尾窗，随后交叉淡化。10 秒窗口 / 1 秒重叠时，10.1 秒音频对应起点 `[0,9]` 秒。
- padding 长度贯穿模型和解码器，混合长度的 WavTokenizer 解码也只处理有效 code，避免补零 code 污染尾部。
- 模型的 16 kHz 输入与 CFM 的 24 kHz noisy 条件分开准备，保留源文件可提供的 24 kHz 信息，避免先降到 16 kHz 后再无谓上采样作为 CFM 条件。
- 支持文件分片、批处理、OOM 拆批回退及推理 manifest。

SenSE 的 `sense_cfg_null_mode` 有两种：`token_and_noisy` 同时丢弃 token 和 noisy 条件；`token_only` 仅丢弃 token，保留 noisy 条件。DLM 的 `steps` 和 CFM 的 `sense_nfe_step` 是两个独立循环，不能把“2 步 DLM”描述为整个波形生成只需两步。

Native AR 使用 [enhance_ar/inference.py](enhance_ar/inference.py) 的独立入口，按 EOS 或 token 上限停止。根目录 `train.py --model-arch` 只接收 Dream/Native DLM，AR 训练应走 `python -m enhance_ar.train`。

## 5. 实验得到了什么

详细数值、限制和来源见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)；[CSV 清单](docs/experiment_inventory.csv) 收录 107 个本地评测目录，包括 52 个 URGENT nonblind、50 个 AATC 和 5 个其他测试目录，每行保留配方、解码参数、指标、样本数和原始文件路径。

现有结果支持以下阶段性判断：

1. **Dream + Whisper r64 是当前值得继续沿用的候选配方。** 在 URGENT nonblind 的 150k、微调 CFM、legacy 2 步记录中，CAcc 为 0.8088；相同条件下 Native DLM 为 0.7937。Native 的音质和说话人指标接近，提供了明显更小的生成主干对照。
2. **少步 DLM 已具有实际价值。** 同一 Whisper r64 的 legacy 2 步 CAcc 高于 winner 32 步记录的 0.7950；这是策略与步数的联合比较，不能只归因于步数。AATC 上的最佳步数也不完全相同。
3. **音质分数与内容、说话人保持不能互相替代。** token-only CFG 提高 DNSMOS/UTMOS/NISQA 的同时，可能降低 CAcc 或 speaker similarity；WavTokenizer 对照也出现部分音质代理更高、内容和音色保持较低的现象。
4. **Native DLM 优于当前 Native AR 配方的主要评测结果。** 这是当前容量、训练和解码设置下的实证，不是对所有 AR/DLM 的一般性结论。
5. **ASR 辅助任务没有形成明确的统一收益。** 已有 24 kHz 对照在部分音质指标上略好，但 URGENT CAcc 下降；同时 SE 数据配比也改变，不能把结果完全归因于 ASR loss。
6. **解码器和 noisy 条件是关键变量。** CFM 微调在若干指标上有收益；使用 clean waveform 替换 CFM 条件后，说话人相似度大幅上升。这类 oracle 实验只用于定位瓶颈，不能作为可部署增强结果。

WavLM → Whisper 的现有实验同时更换了数据质量筛选、语言配比和时长桶，因此也不是只更换 encoder 的严格消融。当前没有依据声称某项单独改动解释了全部增益。

## 6. 代码导航与运行入口

| 目录 / 文件 | 主要职责 |
| --- | --- |
| `train.py` | Dream / Native DLM 训练、SE/ASR loss 分发、检查点与运行元数据 |
| `enhance_dream/` | 条件编码器、DLM、mask、tokenizer/decoder 后端、DLM 推理 |
| `enhance_ar/` | Native AR 配置、模型、训练、带 cache 推理 |
| `online_degrade_pairs/` | 数据清单、加权池、分桶、退化计划、prompt、多任务 batch |
| `configs/` | 训练继承配置、数据配比、退化策略；`backup/` 为历史配方 |
| `evaluation/` | DNSMOS、UTMOS、NISQA、OWSM WER/CER/CAcc、RawNet3/WavLM similarity |
| `scripts/` | 清单构建、质量筛选、推理、评测队列、预览及训练调度工具 |
| `tests/` | 24 个测试模块，覆盖变长、后端、退化、ASR、AR、评测等 |
| `runs/` | 本地 checkpoint、实际运行配置、训练日志及评测；默认被 Git 忽略 |
| `outputs/` / `demos/` | 数据打分、丢包探查、听音与网页样例 |
| `third_party/` | WavTokenizer、SenSE 和 Microsoft WavLM 的仓库内实现 |
| `docker/` | 训练/推理镜像演进与独立 ESPnet 评测环境 |

下列命令均在仓库根目录、具有项目依赖和可用权重的环境中执行。历史运行使用 `docker/` 中的训练镜像系列；当前系统 `python3` 不包含完整依赖。模型和数据路径需要与实际挂载一致，尤其是配置中的外部 SenSE 路径。

```bash
# Dream + Whisper r64，Stage 1
accelerate launch --num_processes 4 train.py \
  --config configs/train_varlen_s3_sense_16k_whisper_lw_lora64_stage1.yaml

# Stage 2，从 Stage 1 的 50k 继续到绝对步数 150k
accelerate launch --num_processes 4 train.py \
  --config configs/train_varlen_s3_sense_16k_whisper_lw_lora64_stage2.yaml \
  --resume runs/train_s3_sense_16k_whisper_layerweighted_lora64/latest.pt

# Native DLM / AR
python train.py \
  --config configs/train_varlen_s3_sense_16k_whisper_lw_native162m_stage1.yaml
python -m enhance_ar.train \
  --config configs/ar/train_native_audio_ar_162m_stage1.yaml

# DLM 批量增强；使用 run config 的默认 CFM 权重
python scripts/infer_batch.py \
  --run-dir runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2 \
  --checkpoint runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt \
  --input-dir /path/to/noisy --output-dir outputs/my_restore \
  --decode-strategy legacy --steps 2 --device cuda:0

# Native AR 批量增强
python -m enhance_ar.inference \
  --run-dir runs/train_s3_sense_16k_whisper_layerweighted_native_ar_162m_stage2 \
  --input-dir /path/to/noisy --output-dir outputs/my_ar_restore --device cuda:0
```

要复现实验表中的 CFM 微调结果，还必须在 DLM 推理时用 `--sense-fm-ckpt` 指定表格对应的权重；仅指定增强模型 checkpoint 不够。token-only 实验还需指定 `--sense-cfg-null-mode token_only` 和相应 `--sense-cfg-strength`。具体评测命令见 [evaluation/README.md](evaluation/README.md)。

## 7. 当前文档和复现需要注意的地方

- 根 README 的主体是 2026-08-05 的旧服务器记录，`MODEL_DOWNLOADS.md` 也是历史环境说明。旧文档提到的 `scripts/train.sh`、`scripts/eval_gsr.py` 等入口当前不存在；新工作应使用本说明列出的入口。
- `configs/backup/train_5090_plus_stage2_strong.yaml` 和 `train_V2_stage1.yaml` 的 `extends: train_5090_plus.yaml` 当前找不到对应文件，它们是历史材料，不能直接运行。
- 默认配置多未开启在线验证（`valid_every: 0`）。W&B 最后一个训练 batch 的 loss/token accuracy 不等于固定验证集结果，也不能跨 tokenizer 或 AR/DLM 目标直接排行。
- CAcc 评测曾修复 ESPnet config 路径替换错误：词表中的 `.` 不能当作目录改写。当前代码已修复，但历史 transcript cache 仍应核对版本与修复来源；本次只检查已有汇总数值的一致性，没有重新运行 OWSM。
- 某些 demo 和旧 BUGS 描述与正式入口不同步；变长分块尾窗问题在当前正式推理路径中已有修复及测试。
- 模型权重、数据 manifest、评测音频和部分脚本不都受 Git 跟踪。仅克隆源码无法自动得到本次看到的全部实验状态；迁移时还需要保存对应 run config、decoder 权重标识和原始评测文件。

本次完成了 **87 个 Python 文件 AST 语法检查、37 个 YAML 解析及直接继承路径检查**；对纳入清单的 **67 份 ASR 汇总**检查 `CAcc = 1 - CER` 和编辑计数，对 **301 项音质均值**与逐句 CSV 核对，并排除了 DNSMOS CSV 的 `Average` 汇总行。上述数值核对无不一致。

运行验证受当前环境限制：系统缺少 PyTorch、pytest、NumPy 等，未能执行测试套件；退化 audit 脚本也因包初始化导入 `soundfile` 失败而未运行。本次未将静态检查等同于模型可运行性验证。

接下来最有价值的工作是固定数据与解码器，完成 Whisper/WavLM、ASR 开关和少步策略的严格对照；统一保存推理时完整 decoder/CFG/seed 元数据；配合逐类退化、语言和人工听音分析选择最终配方。
