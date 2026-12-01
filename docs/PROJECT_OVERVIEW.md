# Dream-GSR：Dream＋S3级联流程详解

本文详细介绍Dream离散语义前端与CFM解码器的级联路径。2026-12的全部主线还包括LongCat、Native连续latent联合模型及冻结CTC条件；完整结构入口见[CODE_LAYOUT.md](CODE_LAYOUT.md)，当前数据与训练量见[DATA_RECIPE.md](DATA_RECIPE.md)。下文历史参数不自动适用于其他模型。

本文档面向第一次接触项目的人，说明项目要解决的问题、端到端链路、训练阶段和
各阶段最重要的参数。具体路径清单见 `LOCAL_PATHS.md`，完整参数以 `configs/*.yaml`
和运行目录中的 `config.json` 为准。

## 1. 项目在做什么

Dream-GSR 是一个生成式语音修复和增强项目。输入是带噪声、混响、带宽限制、编码
失真或丢包的语音，输出是尽量干净、自然，同时保留原说话人和语义内容的语音。

它不是直接预测波形，而是先预测干净语音的离散 audio token，再通过音频解码器还原
波形。当前 16 kHz S3 主线可以概括为：

```text
clean speech
  -> 在线生成 degraded speech
  -> Whisper large-v3 提取 degraded speech 的语义条件
  -> Dream-7B 根据语义条件和自然语言修复指令迭代恢复 clean S3 token
  -> SenSE CFM + BigVGAN 将 token 解码为 24 kHz 语音
  -> 音质、可懂度、说话人相似度评测
```

训练时同时拥有 clean 和在线生成的 degraded 音频；真实使用时只需要 degraded 音频。

## 2. 当前主线模型

先用一句话理解各模块的分工：

- Whisper 负责“听懂”带噪语音中还有哪些内容和说话信息。
- Dream 负责根据这些信息推断干净语音应该对应哪些 audio token。
- SenSE CFM 和 BigVGAN 负责把预测的 token 重新生成可播放的语音。

### 2.1 整体架构

```text
degraded speech（16 kHz）
  -> 冻结 Whisper（32 层、1280 维）
  -> 可训练层加权和 MLP（1280 -> 3584）--------+
                                                |
自然语言修复指令 -------------------------------+-> 拼接为一条序列 -> Dream-7B + LoRA
                                                |                         |
clean speech -> 冻结 S3Tokenizer -> mask token -+                         v
                                                                  4096 类输出头
                                                                          |
                                                                          v
                                                                   预测 S3 token ----+
                                                                                     |
degraded speech（作为解码条件）------------------------------------------------------+-> SenSE CFM
                                                                                           |
                                                                                           v
                                                                                    Mel -> BigVGAN
                                                                                           |
                                                                                           v
                                                                                    24 kHz 增强语音
```

这不是一个直接把 noisy waveform 回归成 clean waveform 的网络。Dream 处理的是离散的
语音 token，最终波形由单独的生成式音频解码器产生。

### 2.2 输入条件：Whisper 编码器

带噪语音首先进入冻结的 Whisper large-v3 encoder。Whisper 不在这里做文字转写，而是
输出随时间变化的语义特征，告诉后面的 Dream：这段音频大致说了什么、哪里有有效语音。

Whisper 有 32 个 Transformer 层。项目不只使用最后一层，而是为 32 层各学习一个
权重，再将它们加权合并。这样模型可以自己选择偏声学的浅层信息和偏语义的深层信息。
合并后的 1280 维 Whisper 特征经过 LayerNorm 和两层 MLP，投影成 Dream 使用的
3584 维条件向量。Whisper 和 S3 都约为每秒 50 帧，因此时间上可以自然对应。

这里需要区分两件事：Whisper 主干被冻结；32 个层权重和后面的 MLP 投影会训练。

### 2.3 训练目标：S3 audio token

训练时有一份 clean speech。冻结的 S3Tokenizer 将它编码成整数序列，每秒约 50 个
token，每个 token 的取值为 0 到 4095。以 10 秒音频为例，目标长度大约是 500 个
token。

程序随机遮住其中一部分 token，例如：

```text
原始 clean token：  81  305  1402  76  912  44
送给 Dream：         81  MASK  MASK  76  MASK  44
监督答案：                 305  1402      912
```

Dream 只在被遮住的位置计算 4096 分类交叉熵。audio input embedding 负责把已知 S3
token 转成 3584 维向量，MASK 使用单独的 special-token embedding；audio output head
再把 Dream 的 3584 维输出映射回 4096 个 token 类别。

### 2.4 核心生成器：Dream-7B

进入 Dream 的不是一条纯 token ID 序列，而是一条已经转换成 3584 维向量的
`inputs_embeds`。其中混合了三种内容：

- 修复指令：先由 Dream tokenizer 转成文本 token，再查 Dream 文本 embedding。
- Whisper 条件：连续的浮点特征帧，不是离散 token，也不经过 Dream tokenizer。
- S3 目标：离散的 0 到 4095 code，经过项目自己的 audio input embedding。

代码实际拼接顺序如下：

```text
<|task_restore|>
<|begin_of_instruction|>
  Dream tokenizer 产生的修复指令文本 token
<|end_of_instruction|>
<|begin_of_condition|>
  Whisper frame 1, frame 2, ..., frame L 的连续条件向量
<|end_of_condition|>
<|begin_of_clean_audio|>
  S3_1, MASK, S3_3, ..., MASK, S3_L
<|end_of_clean_audio|>
```

特殊边界标记使用项目自己的 custom special-token embedding。变长 batch 中还会同时
生成 attention mask，让 Dream 忽略 prompt、Whisper 条件和 S3 序列右侧的 padding。

训练标签在指令段和 Whisper 条件段全部设为 `-100`，不计算 loss；只有被 MASK 的
S3 位置保留真实的 S3 code ID，并通过 4096 类 audio output head 计算交叉熵。因此：

```text
被遮住和被预测的是 S3 token。
Whisper 提供的是连续条件特征，不是 Whisper token。
文本指令使用的才是 Dream tokenizer 的文本 token。
```

自然语言指令来自本次在线退化，例如要求去噪、去混响或修复通信失真。Dream 主干是
28 层、hidden size 3584 的 diffusion language model。原始 7B 权重保持冻结，在所有
线性层上加入 `r=64`、`alpha=128` 的 LoRA，让模型学会根据指令和 Whisper 条件恢复
audio token。

它与普通从左到右生成的 AR 模型不同：训练时学习补全被遮住的位置；推理时从一串
MASK 开始，经过默认 32 轮预测，逐步确定完整的 clean token 序列。

### 2.5 波形解码：SenSE CFM + BigVGAN

Dream 输出的只是 S3 token，还不能直接播放。推理时，SenSE CFM 同时接收预测 token
和带噪语音的 Mel 条件，生成目标 Mel 频谱；BigVGAN 再把 Mel 频谱转换成 24 kHz
波形。默认 CFM 使用 8 个采样步，CFG strength 为 0.5。

SenSE 和 BigVGAN 只在推理时加载，训练 Dream 时不参与前向、反向或参数更新。训练
loss 因此只表示 token 预测能力，不能单独代表最终波形音质。

## 3. 训练时具体更新哪些部分

### 3.1 Dream LoRA 主线

Stage 1 和 Stage 2 使用完全相同的可训练模块。Stage 2 从 Stage 1 checkpoint 恢复
这些参数和优化器状态，改变的是退化难度与学习率，不会额外解冻模型。

| 模块 | 是否训练 | 参数量或说明 |
| --- | --- | --- |
| Dream-7B 原始权重 | 冻结 | Transformer 原始权重、原始文本 embedding 和文本输出头不更新 |
| Dream LoRA adapter | 训练 | 161,480,704；插入 `all-linear` 线性层 |
| Whisper large-v3 主干 | 冻结 | 只提取 32 层语义特征，不进入优化器 |
| Whisper 层权重和条件投影 | 训练 | 与输出 LayerNorm 合计 17,449,504 |
| audio input embedding | 训练 | 14,680,064；把 S3 token 映射到 Dream hidden space |
| custom special-token embedding | 训练 | 46,592；学习任务和音频边界 token |
| audio output head | 训练 | 14,680,064；从 Dream hidden state 预测 4096 类 S3 token |
| S3Tokenizer | 冻结 | 训练时只把 clean speech 编码成监督 token |
| SenSE CFM 和 BigVGAN | 不加载 | 只在推理时负责从预测 token 生成波形 |
| 在线退化器 | 无可训练参数 | 动态生成 degraded speech，不参与反向传播 |

主线实际参数统计如下：

| 统计 | 参数量 |
| --- | ---: |
| 增强模型总参数（不含独立冻结的 S3Tokenizer） | 8,485,602,848 |
| 可训练参数 | 208,336,928 |
| 冻结参数 | 8,277,265,920 |
| 可训练比例 | 2.4552% |

一次训练前向和反向可以理解为：

```text
degraded speech
  -> 冻结 Whisper
  -> 可训练的 32 层权重混合 + 条件投影
  -> 冻结 Dream 主干 + 可训练 LoRA
  -> 可训练 audio output head
  -> masked token CE loss

clean speech
  -> 冻结 S3Tokenizer
  -> 只产生监督标签，不接收梯度
```

虽然 Dream 原始权重被冻结，梯度仍会穿过 Dream 主干，用来更新 LoRA、条件投影、
audio embedding 和 audio output head。所有可训练参数使用 fp32 保存和更新，主体前向
采用 bf16 混合精度。

### 3.2 其他训练分支

| 分支 | 训练部分 | 冻结部分 |
| --- | --- | --- |
| WavLM 条件分支 | Dream LoRA、WavLM 层权重、条件投影、audio embedding/head | WavLM-Large 原始权重、Dream 原始权重 |
| Native Audio DLM | 全部 Native DLM、audio embedding/head、Whisper 层权重和投影，共 169,466,400 | Whisper 主干、S3Tokenizer |
| Native Audio AR | 全部 causal LLaMA AR 模型、Whisper 层权重和投影，共 169,467,168 | Whisper 主干、S3Tokenizer |
| WavTokenizer 目标分支 | Dream LoRA、条件投影、audio embedding/head | Whisper 主干、Dream 原始权重、WavTokenizer |
| SE + 辅助 ASR | 不新增参数；ASR 样本主要更新 LoRA、条件路径和任务 embedding | Whisper 主干和 Dream 原始文本输出头仍冻结 |

辅助 ASR 样本不使用 audio output head；audio embedding/head 主要由 SE 样本更新。
数据准备阶段没有模型训练，推理和评测阶段也不进行反向传播或参数更新。

## 4. 阶段总览

| 阶段 | 目标 | 主要入口或配置 | 主要产物 |
| --- | --- | --- | --- |
| 0. 数据准备 | 建立 clean/noise/RIR 清单并检查路径 | `configs/data/`、`scripts/build_*manifest.py` | manifest、时长索引 |
| 1. 平衡退化训练 | 学习常见且可恢复的语音失真 | `configs/train_varlen_s3_sense_16k_whisper_lw_lora64_stage1.yaml` | 50k checkpoint |
| 2. 困难退化续训 | 加强复杂组合失真和 hard tail | `configs/train_varlen_s3_sense_16k_whisper_lw_lora64_stage2.yaml` | 150k checkpoint |
| 3. 推理 | 从 degraded speech 生成增强音频 | `scripts/infer_batch.py` | WAV、manifest、summary |
| 4. 评测 | 衡量音质、内容和说话人保持 | `evaluation/`、`scripts/eval_*.sh` | CSV、JSON、SCP、RESULTS |

Stage 2 不是重新训练一个模型，而是从 Stage 1 的 50k checkpoint 继续训练到绝对步数
150k，也就是额外训练 100k 个优化步。

## 5. 阶段 0：数据准备

新的 CFM、Bridge 和 Transfusion 训练入口统一使用
`configs/data/emilia_ovrl340_noise_full.yaml`。clean 仅使用 DNSMOS OVRL >3.40
的 Emilia（原始时长 0.5–30 秒，训练 chunk 最长 10 秒）；噪声使用 DNS、DEMAND、
ESC-US 和 Sound of Traffic 的统一清单，RIR 使用 DNS RIR。clean source 按保留时长
加权，经 CFM 的动态时长分桶后随机组 batch。旧的 MLS/FSD50K/WHAM 等配方已移到
`configs/data/archive/`，只用于历史实验复现。

核心参数如下：

| 参数 | 当前值 | 含义 |
| --- | --- | --- |
| `samples_per_epoch` | 1,000,000 | 一个逻辑 epoch 抽取的样本数 |
| `sample_rate` | 16,000 | 在线退化和条件编码的采样率 |
| `variable_length` | `true` | 保留短句真实长度，长句才截断 |
| `seconds` | 10 | 单条训练音频最大长度 |
| `length_bucketing` | `true` | 相近时长样本组成 batch，减少 padding |
| `length_bucket_boundaries_sec` | `[3, 4.5, 6, 7.5, 9, 10]` | 当前主线时长桶边界 |
| `duration_index_dir` | `configs/duration_index` | 每个清单对应的音频时长索引 |

数据阶段最重要的检查是：manifest 中的文件真实存在、训练集不混入评测集、语言和数据
权重符合预期、时长索引与当前服务器路径一致。

## 6. 阶段 1：平衡退化训练

Stage 1 让模型先掌握常见、相对可恢复的环境和设备失真。在线退化不是固定生成一套
音频，而是训练时动态抽取场景、难度和参数。

场景概率：

| 场景 | 概率 | 典型效果 |
| --- | ---: | --- |
| 无退化 | 12% | 保持原始 clean speech |
| 环境 | 53% | noise、reverb、dynamic EQ |
| 设备 | 25% | microphone、lowpass、downsample、codec |
| 通信 | 10% | codec、packet loss 及其组合 |

Stage 1 主要使用 easy 和 medium 难度，SNR 大致覆盖 0 到 25 dB，避免训练初期被过多
极端样本主导。

主要训练参数：

| 参数 | 当前值 |
| --- | --- |
| `max_steps` | 50,000 |
| `lr` | `5e-5` |
| `warmup_steps` | 1,000，继承基础配置 |
| `lr_schedule` | cosine |
| `save_every` | 10,000 |
| `batch_size` | 每个进程 2 |
| `grad_accum_steps` | 2 |
| `mixed_precision` | bf16 |
| `trainable_param_dtype` | fp32 |
| `max_grad_norm` | 1.0 |
| `seed` / `degradation_seed` | 42 / 42 |

全局有效 batch 的计算方式是：

```text
batch_size x grad_accum_steps x 训练进程数
```

例如 4 NPU 训练时是 `2 x 2 x 4 = 16`。

共同的 mask 参数为：`mask_ratio_min=0.15`、`mask_ratio_max=0.95`、
`mask_full_prob=0.10`、cosine 调度，以及 random/span 混合 mask。S3 目标为 50 Hz，
span 长度为 3 到 33 个 token。

## 7. 阶段 2：困难退化续训

Stage 2 从 Stage 1 checkpoint 续训，目标是覆盖更难、更接近真实通信链路的组合失真。
它降低简单样本比例，提高通信失真，并加入 8% 的 hard compound 场景。

| 场景 | Stage 1 | Stage 2 |
| --- | ---: | ---: |
| 无退化 | 12% | 8% |
| 环境 | 53% | 37% |
| 设备 | 25% | 25% |
| 通信 | 10% | 22% |
| hard compound | 0% | 8% |

hard compound 会组合 noise、reverb、codec、packet loss、lowpass、clip 等效果。Stage 2
的 SNR 最低可到 -5 dB，packet loss 可到 25%，因此必须在 Stage 1 已收敛的基础上训练。

主要参数：

| 参数 | 当前值 |
| --- | --- |
| `resume` | Stage 1 的 `latest.pt` 或 50k checkpoint |
| `max_steps` | 150,000，绝对步数 |
| 新增训练量 | 100,000 步 |
| `lr` | `1e-5` |
| `lr_schedule_start_step` | 50,000 |
| `warmup_steps` | 0 |
| `save_every` | 10,000 |
| 数据、模型、batch、mask | 与 Stage 1 保持一致 |

## 8. 阶段 3：推理

推理从运行目录加载 `config.json` 和 checkpoint。Dream DLM 从全 mask 的 audio token
开始，多轮预测并逐步提交高置信 token；最后由 S3/SenSE 后端生成波形。

核心参数：

| 参数 | 常用值 | 含义 |
| --- | --- | --- |
| `--run-dir` | `runs/<run_name>` | 训练运行目录 |
| `--checkpoint` | 默认 `latest.pt` | 指定要评测的 checkpoint |
| `--steps` | 32 | masked-token 迭代解码轮数 |
| `--temperature` | 0 | 贪心解码，便于可重复评测 |
| `--decode-strategy` | `legacy` | 也支持 `winner`、`reconsider` |
| `--chunk-seconds` | 默认训练最大长度 | 长音频分块长度 |
| `--overlap-seconds` | 1.0 | 相邻音频块交叉淡化长度 |
| `--num-shards` | 1 或并行进程数 | 按文件切分推理任务 |
| `sense_nfe_step` | 8 | SenSE CFM 采样步数 |
| `sense_cfg_strength` | 0.5 | SenSE 条件引导强度 |

输出音频为 24 kHz，同时生成 `manifest.jsonl` 和 `summary.json`，用于追踪输入、输出、
checkpoint 和推理参数。

## 9. 阶段 4：评测

评测不能只看训练 loss，应至少覆盖下面三类指标：

| 维度 | 指标 | 说明 |
| --- | --- | --- |
| 感知音质 | DNSMOS、NISQA、UTMOS | 无参考音质和自然度代理指标 |
| 内容保持 | WER、CER、CAcc | 使用 OWSM 检查增强后语音是否仍可正确识别 |
| 说话人保持 | RawNet3 SpkSim、WavLM similarity | 检查音色和说话人身份是否保持 |

有 clean reference 时还可计算 PESQ、STOI、SI-SDR 等配对指标。生成式模型可能改变
波形相位和细节，因此 SI-SDR 不能替代听感、可懂度和说话人相似度结论。

评测阶段最重要的参数是评测集路径、checkpoint、推理解码策略、随机种子、音频分块
方式和指标模型版本。对比实验必须固定这些参数。

## 10. 其他实验分支

| 分支 | 与主线的差异 | 主要用途 |
| --- | --- | --- |
| WavLM layer weighting | Whisper 换成冻结 WavLM-Large | 比较语义条件编码器 |
| Native Audio DLM 162M | 不使用 Dream，从零训练 audio-only masked DLM | 比较预训练语言模型的价值 |
| Native Audio AR 162M | 使用 next-token prediction 自回归生成 | 比较 AR 与 masked diffusion 生成 |
| WavTokenizer Large | 目标改为 75 token/s，直接由 WavTokenizer 解码 | 比较不同 audio tokenizer |
| SE + 辅助 ASR | 20% 样本执行 ASR 任务，最长 15 秒 | 增强内容保持能力 |

Native DLM 和 Native AR 的 Stage 1 学习率为 `2e-4`，Stage 2 为 `5e-5`；其数据、
Whisper 条件、退化策略和训练步数尽量与 Dream LoRA 主线保持一致。辅助 ASR 分支的
关键参数为 `asr_probability=0.20`、`asr_max_seconds=15`、`asr_mask_ratio=1.0`。

## 11. 运行产物与当前环境

训练运行通常保存在 `runs/<run_name>/`：

| 文件 | 内容 |
| --- | --- |
| `config.json` | 本次运行解析后的完整配置 |
| `run_metadata.json` | 数据量、模型和运行环境信息 |
| `parameter_summary.json` | 总参数量和可训练参数量 |
| `checkpoint_step_*.pt` | 模型增量参数、优化器和 RNG 状态 |
| `latest.pt` | 指向最新 checkpoint 的轻量入口 |

当前代码和数据已迁移到昇腾环境。训练通过 `torch_npu` 和 Accelerate DDP 运行；已经
完成正式数据的 4 NPU、4 进程、两步端到端训练验证。诊断任务会分别保存控制器日志、
合并训练日志和逐 rank 日志，具体命令见 `docker/README.ascend.md`。

## 12. 阅读顺序

建议按下面顺序继续了解项目：

1. 本文档：理解整体目标和阶段。
2. `LOCAL_PATHS.md`：确认当前服务器的数据、权重和输出路径。
3. `configs/train_varlen_s3_sense_16k_whisper_lw_lora64_stage1.yaml`：查看当前主线入口。
4. `V2_DEGRADATION.md`：理解 Stage 1/2 的退化课程设计。
5. `VARIABLE_LENGTH.md`：理解变长训练和分桶。
6. `evaluation/README.md`：理解各评测指标及运行环境。
