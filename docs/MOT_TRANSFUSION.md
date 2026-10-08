# Qwen3 双支路 MoT Transfusion：GSE 联合训练

2026-09-30 新增并行 [noisy Mel → clean Mel bridge 实验](MOT_BRIDGE.md)，两卡 × batch 8，global batch=16；本页保留 Gaussian 起点＋额外 noisy Mel 条件的原实验说明与配置。

2026-09-29：已接入现有 `train.py`。当前默认实验从原始文件直接读取到 **24 kHz** 做在线退化和 Mel flow 监督，Whisper/S3 分别使用 16 kHz 副本。确认高采样率源文件可用后，按用户要求从 step 0 重新启动；早先 16 kHz 实验已停止并保留记录。模型效果尚未评测。

## 架构和训练信号

[mot_transfusion.py](../enhance_dream/mot_transfusion.py) 实现双权重骨干，[mot_gse.py](../enhance_dream/mot_gse.py) 把波形、冻结的 Whisper 条件和 S3 标签接入骨干。

语义、声学两个支路分别读取本地 `/aistor/hpc_stor03/sjtu_home/guanyu.chen/WORK/qwen/Qwen3-0.6B-Base` 的全部 28 层 decoder 和 final norm，参数独立。Qwen3 使用 1024 hidden、16 个 query head、8 个 KV head、**head_dim=128**、Q/K RMSNorm 和 half-split RoPE。直接读取原生 safetensors，不依赖当前 Transformers 4.46.3 未提供的 Qwen3 类。

训练适配器调用 `use_s3_io()`，用新初始化的 **4096 个 S3 code + 1 个 BOS** embedding 和独立 4096 类输出头替换文本 I/O；声学输入改为 Mel 投影，删除未使用的声学文本 embedding。两套预训练 decoder 均保留且全参数训练。总可训练参数 **894,094,880**，含冻结 Whisper encoder 共 **1,529,143,840**；该统计不含单独加载的冻结 S3 tokenizer。

```mermaid
flowchart TD
    SRC[原始文件：16/24/44.1/48 kHz 等] --> C[直接重采样到 Clean 24 kHz]
    C --> D[24 kHz 在线退化]
    C -->|16 kHz 副本| S[冻结 S3 tokenizer v1]
    C --> M[直接提取 24 kHz Mel]
    D -->|16 kHz 副本| W[冻结 Whisper + 可训练层加权和 MLP]
    D --> NM[Noisy Mel 投影]
    S --> T[BOS + clean S3 teacher forcing]
    W --> SEM[语义 Qwen3：因果注意力]
    T --> SEM
    M --> XT[x_t = 1-t 乘噪声 + t 乘 clean Mel]
    XT --> ACO[声学 Qwen3：双向注意力]
    NM --> ACO
    SEM -->|每层语义 K/V| ACO
    SEM --> NTP[S3 next-token CE]
    ACO --> FM[Flow velocity MSE]
```

每层分别计算两个支路的 Q/K/V，拼接 K/V 后按不同 mask 做 attention；各自的 norm、attention 输出投影和 MLP 独立。mask 的可见范围如下：

| Query | 语义条件前缀和 S3 序列 | 声学帧 |
| --- | --- | --- |
| 语义 | 因果，仅当前位置及之前 | 不可见 |
| 声学 | 全部有效位置 | 全部有效位置，双向 |

Whisper 本身可编码整段 degraded 音频，语义 token 可以看到完整 noisy 条件前缀，但看不到后续 clean token 或声学 target。训练时声学支路可以看到完整 clean S3 teacher forcing 序列；flow loss 通过 attention 的语义 K/V 反传到语义支路，无需对离散采样求导。

- **NTP**：`BOS, s0, s1, ...` 的位置分别预测 `s0, s1, s2, ...`，对全部有效 S3 token 求平均 CE；BOS/padding 无标签。当前 GSE 保留输入时长，不额外预测 EOS；与 Native AR 的 NTP+EOS 存在这项差异。
- **Flow**：`t ~ Uniform(0,1)`，`epsilon ~ N(0,I)`，`x_t=(1-t)*epsilon+t*clean_mel`，目标速度 `clean_mel-epsilon`。对有效 Mel 帧和 100 个频带求平均 MSE。时间 embedding、noisy Mel 和 flow state 分别投影后相加。
- **总 loss**：`1.0 * ntp_loss + 1.0 * flow_loss`。两个 loss 的数值尺度不同，权重可由配置修改，当前未做尺度归一化或损失权重搜索。
- **连续表示**：SenSE/BigVGAN 的 Slaney log-magnitude Mel，24 kHz、100 bands、FFT/window=1024、hop=256、center=False、两端 reflect pad 384、log clamp=1e-5。每条音频先提特征再 padding，避免批内长度改变边界帧；10s 对应 937 帧。源文件直接重采样到 24 kHz 生成对齐的 clean/noisy 波形，flow 不再经过 16 kHz 中转；低采样率源文件按其原有带宽保留在混合语料内。
- **精度**：训练参数和 Adam 状态 FP32、前向 BF16 autocast；flow 插值和目标、RoPE 频率及 loss 在 FP32 计算。28 层均使用梯度检查点。Whisper encoder 与 S3 tokenizer 冻结。

## 对应哪组基线、使用什么数据

论文对应关系：已核对项目根目录的 [TIMUSE 论文](../gyw论文.pdf)。第 3.3 节（PDF 第 3 页）、表 2（第 4 页）的同数据受控比较包含 **AnyEnhance、UDSE、SenSE、TIMUSE**；Dream LoRA / Native MGM / Native AR 属于第 3.4 节、表 3 的建模消融。两组均沿用第 3.1 节的数据与训练配方。论文中的公开 checkpoint 系统比较是第 3.2 节、表 1，未统一训练数据。

本次配置继承的是本仓库 **Whisper layer-weighting 的 Dream LoRA-r64 / Native DLM-162M / Native AR-162M**：

- [Dream LoRA-r64 Stage 1](../configs/train_varlen_s3_sense_16k_whisper_lw_lora64_stage1.yaml)
- [Native DLM Stage 1](../configs/train_varlen_s3_sense_16k_whisper_lw_native162m_stage1.yaml)
- [Native AR Stage 1](../configs/ar/train_native_audio_ar_162m_stage1.yaml)

MoT 配置继承 Native DLM 配方，复用 [en_zh_mls_612_v2.yaml](../configs/data/en_zh_mls_612_v2.yaml) 及其原始 manifest。当前 24 kHz 配置覆盖波形采样率和对应带宽的退化参数，无需复制数据。已检查各 manifest 的音频根目录和抽样文件可访问。

| 项目 | 数据/配置 |
| --- | --- |
| Clean | DNSMOS 筛选后的训练集，18 个来源，共 2,148,082 条，约 6975.3 小时 |
| 英语组 | LibriTTS-R、DNS read、VCTK、SeniorTalk、ESD、LJSpeech、EARS、Expresso、DNS emotional、VocalSet；ESD 沿用原配置分组 |
| 中文组 | AISHELL3 |
| 多语组 | MLS 德、荷、法、西、意、葡、波兰语 |
| 采样 | 英语组 : 中文组 : MLS = **6:1:2**；每组内按保留时长分配来源权重 |
| Noise | 136,092 个文件，DNS、去人声 FSD50K、WHAM train、DEMAND、MusicCaps、pointsource、isotropic |
| RIR | 存储于 DNS impulse_responses：SLR26 模拟 RIR 60,000 个 + SLR28 RIR 248 个，与论文所列来源一致 |
| 音频/标签 | 波形与 flow：24 kHz；Whisper/S3：16 kHz 副本；S3 v1，4096 codes，50 Hz |
| 时长 | 变长，最长 10s，桶边界 `[3,4.5,6,7.5,9,10]` |
| 条件 | 冻结 Whisper large-v3，32 层可训练 scalar mix + MLP，condition dropout=0.05 |
| Stage 1 | `v2_stage1_balanced.yaml`，24 kHz 在线退化，50,000 optimizer steps |
| Stage 2 | `v2_stage2_hard.yaml`，再训练 100,000 步，到绝对 step 150,000 |

清单总时长是语料库存，不代表按自然时长遍历一轮；loader 按语言/来源权重有放回采样，`samples_per_epoch=1,000,000`，同一个音频每次可获得不同裁剪和退化。

论文 §3.1.1 列出英语约 900h、中文 62h、非英语 MLS 约 6000h、噪声约 378h；当前清单对应为 **924.871652h、62.416630h、5988.047949h、378.76h**，语料来源和 6:1:2 配比吻合。当前噪声池另明确列出 pointsource/isotropic 两项（共 6.66h），论文正文未单独展开这两项。PDF 没有逐文件 manifest，不能仅凭其文字核验其他模型是否使用了逐条完全相同的清单。

论文 §3.1.3 的公共测试集是 **AATC 2025：300 对英语/中文音频**，以及 **URGENT 2026 Track 1 non-blind：1023 对多语音频**。它们应作为后续 MoT 对照评测集；当前 MoT 尚未运行这两套评测。当前 24 kHz 实验保留源文件可用的高频信息，按论文的 24 kHz 声学输入设置提取 Mel；联合训练声学生成器仍与论文的独立 CFM 训练不同。

### 源文件采样率核验

2026-09-29 对 18 个 clean manifest 分别读取首条、四分位、中间、四分之三及末条文件的 header，共 90 个文件。文件位于共享数据目录 `/aistor/hpc_stor03/sjtu_home/yiwei.guo/datasets/`，仓库通过 manifest 引用；没有递归扫描该目录。抽查结果如下，不能将其视为每个语料的全量采样率分布：

| 数据来源 | 抽查采样率 |
| --- | --- |
| LibriTTS-R | 24 kHz |
| DNS Read / Emotional / VocalSet、VCTK、Expresso | 48 kHz |
| AISHELL-3 | 44.1 kHz |
| LJSpeech | 22.05 kHz |
| ESD、七种 MLS | 16 kHz |
| SeniorTalk | 16 / 8 kHz |
| URGENT EARS 子集 | 44.1 / 24 / 8 kHz |

例如实际可读的原生 24 kHz 文件是 `LibriTTS-R/train-clean-100/103/1241/103_1241_000000_000001.wav`。新实验使用相同的全部语料，按需直接重采样到 24 kHz；不会因为 MLS 原始文件为 16 kHz 而删去这部分数据。上采样不会增加这些低带宽文件本身缺失的高频内容。

历史 `run_metadata.json` 确认这三组基线的 global batch 都是 16。比较口径如下：

| 项目 | Dream r64 | Native DLM / AR | 本次 MoT |
| --- | --- | --- | --- |
| 全局 batch | 4 卡 × 4 | 1 卡 × 16 | 2 卡 × 8 × 累积 1 |
| Stage 1 LR | 5e-5 | 2e-4，随机初始化 | 5e-5，预训练双 Qwen |
| 完整可训练参数 | 208.337M | 169.466M / 169.467M | 894.095M |
| Token 目标 | masked DLM | masked DLM / NTP+EOS | NTP，不含 EOS |
| 声学生成器 | 另行训练/冻结的 SenSE CFM | 同左 | 联合训练的 Qwen flow |
| 文本 prompt | 历史 run 开启 | 关闭 | 关闭 |

因此这是**同数据、同有效 batch、同 optimizer step 预算**的新增配方，不是等参数量、等 FLOPs 或等墙钟时间消融。退化保留相同的场景/难度混合策略，但当前 24 kHz 配置的低通、重采样和 codec 选择与历史 16 kHz 配置不同。条件 MLP 输出维度、预训练来源、声学监督也有差异。沿用 seed=42，但多进程采样与历史运行不保证逐样本顺序一致。最终比较应使用相同测试集，同时报告模型参数、推理时延和音质/内容/说话人指标；早期训练 token accuracy 不能替代音质评测。

## 启动、日志和续训

使用用户级 conda **dream-gsr-train**。脚本默认解释器是 `/hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-train/bin/python`，可用 `MOT_PYTHON` 覆盖，无项目内 conda 环境。

从项目根目录启动全新 Stage 1：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_mot_gse.sh
```

脚本通过 torchrun 启动两进程、两卡训练；默认 [24 kHz Stage 1 配置](../configs/mot/train_qwen3_mot_gse_24k_stage1.yaml) 设置每卡 batch=8、梯度累积=1、AdamW betas=(0.9,0.95)、weight_decay=0、clip_grad_norm=1、warmup=1000、cosine LR、每 10 步记录、每 10000 步保存。更换 GPU 时将 `CUDA_VISIBLE_DEVICES` 设置为两张卡；`expected_global_batch=16` 校验有效总 batch。

已有 Stage 1 checkpoint 续训：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_mot_gse.sh \
  --resume runs/train_s3_mot_qwen3_06b_whisper_24k_stage1/latest.pt
```

Stage 1 完成后使用 [24 kHz Stage 2 配置](../configs/mot/train_qwen3_mot_gse_24k_stage2.yaml)：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_mot_gse.sh \
  --config configs/mot/train_qwen3_mot_gse_24k_stage2.yaml \
  --resume runs/train_s3_mot_qwen3_06b_whisper_24k_stage1/latest.pt
```

Stage 2 配置已提供，当前仅启动 Stage 1，未设置自动切换。Stage 2 LR=1e-5，调度从绝对 step 50,000 起算。`latest.pt` 是指向完整 checkpoint 的小文件；完整文件保存所有可训练权重、Adam 状态、step 和 RNG，约 10.7 GB/份，冻结 Whisper 按配置重新加载。2026-10-01 从 12,000 步恢复，Gaussian 改用 GPU 0、1，每 10,000 步保存，下次周期 checkpoint 为 20,000 步。此前 Gaussian 使用单卡 batch=4、累积=4、每 1,000 步保存；24 kHz 实验最初从 Qwen 预训练权重初始化，没有恢复旧 16 kHz 实验。不要把一个正在运行的 run 目录用于并发启动。

默认 W&B **offline**，project=`dream-gsr`，记录在 run 目录的 `wandb/` 下；另有 `train_metrics.jsonl`，包含总 loss、`train/ntp_loss`、`train/flow_loss`、token accuracy、梯度范数和吞吐率。没有启动在线云同步。

## 本次验证和运行记录

- 单元/集成测试：`tests/test_mot_transfusion.py`、`tests/test_mot_gse.py`、`tests/test_mixed_task_training.py`、`tests/test_loss_breakdown.py` 的 **15 项测试通过**。包括新增的 24 kHz 配置检查和 10 kHz 高频保留测试，确认只有 S3 副本降到 16 kHz，flow clean/noisy 保持原 24 kHz 波形。
- 历史首次启动（单卡脚本版本）：GPU 1（A800-SXM4-80GB），2026-09-29 19:09（Asia/Shanghai）从 step 0 启动，PID=896799，总目标 50,000 步。该进程已结束；当前双卡续训见上方说明及 [2026-10-01 启动记录](../outputs/mot_resume_20261001_131941/launches.json)。
- 真实训练已完成首个 optimizer step：总 loss=50.3958、NTP=10.6478、flow=39.7480，梯度范数=390.2668（裁剪前），均有限。运行元数据确认 `source_sr=24000`、`codec_sr=16000`、global batch=16、`resume=null`。
- 当前运行目录：[train_s3_mot_qwen3_06b_whisper_24k_stage1](../runs/train_s3_mot_qwen3_06b_whisper_24k_stage1/)，其中 `train.log`、`train.pid`、`launch.json`、`run_metadata.json` 和 `train_metrics.jsonl` 保存实际状态。
- 历史 16 kHz 验证：真实数据两步 smoke 完成保存/恢复，见 [mot_gse_smoke.log](../outputs/mot_gse_smoke.log)。旧持续训练 PID=109850 已停止，最后日志为 step 720；[旧 run](../runs/train_s3_mot_qwen3_06b_whisper_stage1/) 和 `stopped.json` 保留。旧配置 `train_qwen3_mot_gse_stage1.yaml` / `stage2.yaml` 仍用于复现 16 kHz 配方。

```bash
tail -f runs/train_s3_mot_qwen3_06b_whisper_24k_stage1/train.log
```

当前完成的是联合训练接口和连续 Mel 的 `sample_flow()`。完整 waveform 推理还需要把自回归 S3 生成、flow 采样与 BigVGAN 串起来；现有 SenSE CFM 推理脚本不能直接加载这类 checkpoint。本次尚未进行 waveform 推理、音质评测或收敛判断。
