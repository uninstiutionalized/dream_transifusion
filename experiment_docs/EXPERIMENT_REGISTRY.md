# Dream-GSR / TIMUSE 实验登记

> 2026-12-01：[URGENT200 每10k生成验证与历史checkpoint补测](URGENT200_VALIDATION_20261201.md)，LongCat rate-matched退役后为5组36个checkpoint；[代码包改名与退役记录](JOINT_CFM_RENAME_LONGCAT_RETIRE_20261201.md)。

> 2026-12-01：[CFM loss 与实际生成质量差异审计](CFM_LOSS_GENERATION_AUDIT_20261201.md)：末 500 步日志、Native 训推条件/长度差异、连续模型与 S3 采样协议差异及验证缺口。

> 2026-12-01：[CTC 同分布 500 条与 Native 联合模型 URGENT 评测](CTC_TRAIN500_NATIVE_URGENT_20261201.md)。

> 2026-11-30：当前统一入口为[模型、数据与实验资产总览](PROJECT_INVENTORY_20261130.md)。
> 本文保留历史实验说明；Dream Transfusion专属配置已按用户要求退役删除，历史权重和结果仍保留。
> 旧smoke/debug/benchmark/profiler输出的清理状态见[逐目录记录](inventory_20261130/CLEANUP.md)。

本文档把师兄论文 `icassp_paper/gyw论文.pdf`、当前仓库的配置和 `runs/` 产物对齐。路径均以当前服务器为准：

```text
PROJECT=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
DATA=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset
CKPT=/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints
SENSE=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE
```

“已运行”表示仓库中存在 checkpoint、推理产物或评测日志；只有“论文配置”而没有本地产物的内容，标为论文/外部基线。

## 1. 项目主链路

项目是两阶段语音增强系统，不是一个端到端 waveform 模型：

```text
退化语音 y
  ├─ 16 kHz Whisper large-v3（冻结） -> 多层加权语义条件 C(y)
  ├─ Dream / Native DLM -> clean S3 token z_hat（4096 类，50 token/s）
  └─ 24 kHz Mel(y) + z_hat -> SenSE CFM -> clean Mel -> BigVGAN -> 24 kHz 波形
```

- Dream 训练只计算被 mask 的 S3 token 交叉熵；Whisper、S3Tokenizer、CFM、BigVGAN 不更新。
- CFM 单独用 clean/noisy 音频对训练，目标是 clean Mel 与 flow velocity 的 MSE；训练时使用 clean 音频生成 oracle S3 token。
- Dream 和 CFM 没有 waveform-level 端到端反传，推理时才串起来。

## 2. 论文报告的配置

论文第 2--3 页明确的参数如下。论文没有给出 CFM 的完整训练配置，因此不能仅凭论文确定它对应哪一个本地 CFM checkpoint。

| 部分 | 论文配置 |
| --- | --- |
| 语义模型 | Dream-v0-Instruct-7B 初始化；7B 主干冻结；所有线性层 LoRA，`r=64`、`alpha=128`、dropout `0.05`；约 162M 可训练参数 |
| 语义条件 | 冻结 Whisper large-v3，退化语音重采样到 16 kHz；学习 32 个 encoder layer 的 softmax 标量权重，再 LayerNorm + Linear 投影 |
| 语义目标 | clean 音频的 S3 token，单 codebook 4096 类、50 token/s；S3Tokenizer 冻结 |
| Dream mask | `t~U(0,1)`；`rho_min=0.15`、`rho_max=0.95`；随机 mask 与连续 span mask 混合；10% steps 使用 fully masked 输入 |
| instruction | 训练时 degradation-aware 模板，instruction dropout `10%`；推理固定 generic restoration instruction。这个 10% 不是 CFM `cond_drop_prob` |
| Stage 1 | AdamW，50k updates，batch size 16，peak LR `5e-5`，cosine annealing |
| Stage 2 | 在 Stage 1 后继续 100k updates，peak LR `1e-5`；合计 150k updates |
| 数据 | clean：LibriTTS-R、DNS5、VCTK、URGENT SeniorTalk/EARS、ESD、LJSpeech、Expresso、AISHELL-3、MLS；噪声：DNS5/FSD50K/WHAM/DEMAND/MusicCaps；约 900 h 英语、62 h 中文、6k h 其他 MLS、378 h 噪声；语言采样权重 6:1:2 |
| 推理 | Dream 两步 masked decoding；随后 CFM 8 steps；论文写的是 **token-only CFG，gamma=0.5**；RTX5090 RTF `0.104` |
| 评测 | URGENT 2026 Track-1 non-blind 1023 条；AATC 2025 300 条；DNSMOS、NISQA、CAcc、SpkSim |

论文没有报告 CFM 的 `audio_drop_prob`、`noisy_audio_drop_prob`、`cond_drop_prob`、CFM LR/updates/batch、ODE 初始状态或具体 checkpoint。

论文中还列出了 AnyEnhance、UDSE、SenSE、BSRNN-Flow、UniPASE、Sidon-v0.1、Metis-SE、LLaSE-G1、UniSE 等系统级对照；这些是论文/官方 checkpoint 基线，不是当前仓库训练出来的模型。论文的 controlled comparison 也说明 TIMUSE、AnyEnhance、UDSE、SenSE 在匹配 recipe 下各训练 150k updates，但仓库只保留了本项目 Dream/CFM 相关实现和产物。

## 3. Dream / 语义模型实验

这些配置位于 `configs/train_*.yaml` 和 `configs/ar/*.yaml`，运行产物位于 `runs/train_*`。

| 实验族 | 配置与已保存产物 | 结构和关键参数 |
| --- | --- | --- |
| **Whisper-LW LoRA64 主线** | `train_varlen_s3_sense_16k_whisper_lw_lora64_stage1/2.yaml`；`runs/train_s3_sense_16k_whisper_layerweighted_lora64[_stage2]` | 16 kHz Whisper layer weighting + Dream-7B LoRA；S3 50 Hz；LoRA `64/128/0.05`；Stage 1 50k、LR `5e-5`；Stage 2 到 150k、LR `1e-5`；16 kHz V2 balanced/hard 退化；常见本地 batch 为 4/进程 |
| **WavLM-LW LoRA64** | `train_varlen_s3_sense_16k_wavlm_lw_lora64_stage1/2.yaml`；对应 `runs/train_s3_sense_16k_wavlm_layerweighted_lora64[_stage2]` | 将 Whisper 替换为冻结 WavLM-Large，多层加权；其他 S3、LoRA、Stage 1/2 设定基本与主线一致 |
| **WavLM-LW LoRA128** | `train_varlen_s3_sense_16k_wavlm_lw_lora128_stage1/2.yaml`；对应 `runs/train_s3_sense_16k_wavlm_layerweighted_lora128[_stage2]` | `r=128`、`alpha=256`，其余与 WavLM-LW64 对齐；用于 rank/capacity 对照 |
| **Native Audio DLM 162M** | `train_varlen_s3_sense_16k_whisper_lw_native162m_stage1/2.yaml`；对应 `runs/train_s3_sense_16k_whisper_layerweighted_native162m[_stage2]` | 不构造 Dream-7B/LoRA；随机初始化 Native masked audio DLM，约 169.5M 总可训练参数；Whisper 条件仍保留；Stage 1 LR `2e-4`、Stage 2 LR `5e-5`，batch 16 |
| **Native Audio AR 162M** | `configs/ar/train_native_audio_ar_162m_stage1/2.yaml`；对应 `runs/train_s3_sense_16k_whisper_layerweighted_native_ar_162m[_stage2]` | Native causal/AR 音频模型，随机初始化；Whisper 条件、16 kHz、S3 50 Hz 和 Stage 1/2 课程基本对齐 Native DLM |
| **V2 + auxiliary ASR** | `train_varlen_s3_sense_v2_stage1/2_asr.yaml`；对应 `runs/train_s3_sense_v2_stage{1,2}_balanced/hard_asr` | 旧的 24 kHz WavLM/S3 主线；额外 ASR 样本概率 `0.20`，最长 15 s，ASR mask ratio `1.0`；Dream 仍用 LoRA `r=32, alpha=64`，Stage 1/2 为 50k/150k、`5e-5/1e-5` |
| **V2 基础 / en75+MLS25** | `train_varlen_s3_sense_v2_stage1/2.yaml`、`train_en75_mls25.yaml`、`train_s3_sense.yaml` | 24 kHz S3 早期/基础分支；WavLM 条件、LoRA `r=32`；既有固定长度也有变长版本 |
| **Packet-loss 变长分支** | `train_varlen_s3_sense_packet.yaml`；`runs/train_s3_sense_en75+mls25_varlen_packet_lora_24k` | 24 kHz、最长 10 s、batch 2、grad accumulation 2；SNR `-5..25 dB`；packet loss 概率 `0.10`、丢包率 `0.02..0.10`；用于通信失真实验 |
| **WavTokenizer 历史分支** | `train_varlen_wavtokenizer_16k_whisper_lw_lora64_stage1/2.yaml`；对应 `runs/train_wavtokenizer_16k_whisper_layerweighted_lora64[_stage2]` | Whisper 16 kHz + WavTokenizer，75 token/s；LoRA64；这是旧 codec 目标，不是论文最终 S3 50 Hz 主线 |

论文最终描述对应的本地 Dream 主线最接近 **Whisper-LW LoRA64 Stage 1 50k -> Stage 2 150k**；其他分支是语义编码器、参数化方式、数据课程或目标 tokenizer 的对照。

## 4. SenSE CFM 训练基线

近期 URGENT 统一 Dream 2 步的 CFM 结果、三组数据管线说明和完整指标见
[`URGENT_CFM_SUMMARY_20261015.md`](URGENT_CFM_SUMMARY_20261015.md)。专用 smoke 输出已清理；正式 CFM、Transfusion 和正在运行的全噪声 Sense 重训仍保留。

完整 CFM 训练配置在相邻仓库 `SenSE/src/sense/configs/`，当前仓库的 Ascend 版本在 `configs/sense_cfm_ascend/`。

| CFM 基线 | 初始化与训练配置 | 权重/用途 |
| --- | --- | --- |
| **SenSE 官方 Base 预训练（外部权重）** | 原始 SenSE 项目的 `SenSE_CFM_Base.yaml`；未显式写 conditioning，构造函数默认值为 `audio_drop=0.5`、`noisy_audio_drop=0.3`、`text_drop=0.3`、`cond_drop=0.2`；这里记录的是外部模型的原始训练配置，不是 Dream-GSR 本仓库执行过的训练 | `checkpoints/SenSE/SenSE_Base/SenSE_CFM.safetensors`（从 `ASLP-lab/SenSE` 下载）；作为所有 FT/热启动的初始化 |
| **严格 enhancement FT（历史 A800 主基线）** | `SenSE_CFM_Enhancement_FT.yaml`；从 Base 初始化；clean mask `[1,1]`、noisy mask `[0,0]`；`audio_drop=0`、`cond_drop=0`；LR `1e-5`、warmup 1000、batch 32/GPU；选第 9000 update | `.../SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors`；Dream-GSR 的 `cfm_clean24k_ft_winner` 主要使用它 |
| **CFG 专项 FT（隐藏但真实存在）** | `SenSE_CFM_Enhancement_FT_CFG.yaml`；与严格 FT 基本相同，唯一关键变化 `cond_drop_prob=0.1`；训练代码命中后同时丢 clean/noisy/text 条件（all-null） | `...enhancement_ft_cfg10/model_10000_infer.safetensors`、`model_last.pt`；有 oracle-token URGENT 评测 |
| **Scratch CFM** | `SenSE_CFM_Enhancement_Scratch.yaml`；随机初始化；`noisy_mask_ratio=[0,0.8]`；`cond_drop=0.2`；LR `7.5e-5`、warmup 20000、batch 32/GPU | `...enhancement_scratch/model_50000...120000_infer.safetensors`、`model_last.pt`；在若干 Dream/ASR 结果目录中作为 scratch 对照 |

这里所说的“师兄 CFM 三个配置”就是上面的 **严格 enhancement FT、CFG 专项 FT、Scratch CFM**。
`SenSE_CFM_Base.yaml` 是 SenSE 官方外部预训练模型及初始化权重，不是本仓库另外跑出的第四个
对照实验。三条配置都使用同一个 DiT CFM 主体（`dim=1024`、`depth=22`、`heads=16`、
100-band BigVGAN Mel）；差异主要在初始化、条件丢弃、退化数据和学习率。

三条配置的历史 oracle-token 评测结果也已保存在 SenSE 仓库中。它们用于隔离 CFM 本身，
输入的是 clean 音频产生的 oracle S3 token，不是完整 Dream 端到端结果，因此不能直接和
当前 Ascend URGENT `*_steps*` 表格横比：

| 配置 | 评测输出目录 | DNSMOS SIG/BAK/OVRL | NISQA MOS | UTMOS |
| --- | --- | ---: | ---: | ---: |
| 严格 enhancement FT（9k） | `CGY_WORK/code/gse_baseline/SenSE/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/oracle_token_infer_9kstep/urgent2026_simulation_non_blind/eval` | 3.363 / 3.977 / 3.067 | 3.436 | 2.546 |
| CFG 专项 FT（10k） | `CGY_WORK/code/gse_baseline/SenSE/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft_cfg10/oracle_token_infer_10kstep/urgent2026_simulation_non_blind/eval` | 3.368 / 3.971 / 3.068 | 3.430 | 2.528 |
| Scratch CFM（6k 推理输出） | `CGY_WORK/code/gse_baseline/SenSE/ckpts/SenSE_CFM_Base_clean24k_enhancement_scratch/oracle_token_infer_6kstep_crossfade/urgent2026_simulation_non_blind/eval` | 3.304 / 3.974 / 3.015 | 3.534 | 2.409 |

### 4.1 Ascend CFM/Bridge 对照

2026-11-24：按用户要求删除 S3 28 层、30s、20k＋40k 旧实验的全部训练输出与
checkpoint，已退出当前有效实验清单；[删除记录](CFM_EMILIA_ESCUS_TRAFFIC_28X1024_20261018.md)。
S3 22 层、10s 基线继续保留，旧模型的历史评测数值保留供查阅。

2026-11-11 新增[LongCat 官方幅度 CFM](CFM_LONGCAT_OFFICIAL_22X1024_10S_20K40K_20261111.md)：
22层、10s、20k＋40k，与同期S3基线对齐，明确 `waveform_scale=32767.0`。
旧LongCat CFM因漏缩放已作废，训练及两路推理结果按用户要求删除。

大多数历史 Ascend 基线把 `audio_drop_prob=0`、`cond_drop_prob=0`，主要比较初始化和 flow 输入结构；当前另有 `cond_drop_prob=0.2` 的 hot CFM 与 Legacy-input Bridge 对照，用于验证 CFG null 分支确实参与训练。完整目录、任务状态和 checkpoint 保留策略见 [`ASCEND_CFM_EXPERIMENTS.md`](ASCEND_CFM_EXPERIMENTS.md)。

| 实验 | 配置 | 关键参数和结构 |
| --- | --- | --- |
| **预训练 FT 复现** | `repro_9000.yaml`、`repro_4500_b16.yaml` | 原始 CFM；加载 Base；8 NPU × batch 8（global 64）复现 9000 steps，另有 8 NPU × batch 16、4500 steps 吞吐对照；24 kHz、10 s 变长、LR `1e-5` |
| **S3 CFM 22 层统一基线** | [`emilia_s3_merged_noise_22x1024_10s_20k40k_8npu.yaml`](../configs/sense_cfm_ascend/emilia_s3_merged_noise_22x1024_10s_20k40k_8npu.yaml) | Emilia / 合并噪声；22×1024、最长 10s、20k＋40k；替代旧单阶段 20k coldstart 的基线位置，详见[任务记录](CFM_EMILIA_S3_22X1024_10S_20K40K_20261111.md) |
| **冷启动 Bridge** | `coldstart_bridge_20000_8npu.yaml`（以及 4 NPU LR `1e-4` 版本） | 新 `HotStartCFM/HotStartDiT`；以 noisy Mel 为 flow 起点 `x0`，向 clean Mel `x1` 流动；架构中没有第二个 `cond_noisy` 分支；随机初始化；8 NPU × batch 16、20k |
| **热启动 CFM（原始架构）** | `hotstart_cfm_20000_b16_4npu.yaml` | 名称中的 hotstart 指加载 SenSE Base，但结构仍为原始 CFM；4 NPU × batch 16、20k、LR `1e-5` |
| **热启动 CFM + CFG 训练** | `hotstart_cfm_20000_b16_4npu_cond02.yaml` | 在上项基础上设置 `cond_drop_prob=0.2`；4 NPU × batch 16、20k、LR `1e-5`；当前任务仍在运行 |
| **Legacy-input 热启动 Bridge** | `legacy_input_hotstart_20000_b16_4npu.yaml`、`legacy_input_hotstart_9000.yaml` | 加载 Base，保留原始 DiT 输入投影形状；noisy Mel 作为 `x0`，旧 `cond_noisy` 通道保留为全零；4 NPU，batch 16（9000 版本 batch 8），LR `1e-5` |
| **Legacy-input 热启动 Bridge + CFG 训练** | `hotstart_bridge_20000_b16_4npu_lr1e4_cond02.yaml` | `cond_drop_prob=0.2`；4 NPU × batch 16、20k、LR `1e-4`；已完成 |
| **Bridge 9000-step/Smoke** | `bridge_9000_8npu.yaml`、`hotstart_smoke.yaml` | Bridge 9000-step 验证和 2-update smoke；用于启动、loss、checkpoint、TensorBoard 验证，不应和完整质量基线混称 |

所有 Ascend CFM 训练都使用 `data_clean24k.yaml` 的在线退化数据：LibriTTS-R、DNS clean、VCTK、Expresso 等 clean source，加 DNS/DEMAND noise 与 DNS RIR；最长 10 s、24 kHz、100-band BigVGAN Mel。

## 5. 推理和 CFG 对照

2026-11-29 [论文 checkpoint 来源核对](TIMUSE_PAPER_CHECKPOINT_AUDIT_20261129.md)：
确认论文系统为 Dream150k + enhancement FT9k CFM；CFM 实体已搬至
`CGY_WORK/code/gse_baseline/SenSE/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors`，
旧 `checkpoints/SenSE` 映射失效。近期 Clean GT S3（OVRL 2.983）与 Dream 两步
（OVRL 3.074）两行属于自训 20k+40k CFM，不能当作论文原始权重的结果。

### 5.1 已实际运行的 CFM 权重对照

在 Dream Stage 2 checkpoint 上，仓库实际保存过如下系统级目录（以 Whisper-LW LoRA64 150k 为最完整样例）：

```text
runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/
  inference_150kstep/urgent2026_nonblind_test/
    cfm_clean24k_ft_winner/       # strict FT, 9000-step CFM
    cfm_pretrained_winner/         # SenSE Base
    cfm_clean24k_scratch_winner/   # scratch CFM
    cfm_clean24k_ft_legacy_s1/     # Dream legacy decode, CFM 1 step
    cfm_clean24k_ft_legacy_s2/     # Dream legacy decode, CFM 2 steps
    cfm_clean24k_ft_legacy_s4/     # Dream legacy decode, CFM 4 steps
    cfm_clean24k_ft_legacy_s*_cfg_token_only/
```

同类目录也存在于 WavLM、Native DLM、Native AR、V2/ASR 等 Dream checkpoint 下。`*_winner` 一般使用 Dream 32 steps、`sense_cfg_strength=0.5`，noisy Mel 作为 CFM 条件；CFM 的 NFE steps 是单独的 `sense_nfe_step` 参数，主线配置默认为 8。也就是说，目录名中的 `s32` 通常指 Dream masked-decoding steps，不能直接理解成 CFM 32 steps。A800 主 pipeline 明确使用 CFM 8 steps、Euler、10 s window/9 s hop、`cfg_strength=0.5`。

论文指标可以在以下历史结果中逐项复现：

```text
runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/
  inference_150kstep/{aatc2025_test,urgent2026_nonblind_test}/
    cfm_clean24k_ft_legacy_s2_cfg_token_only/
```

该结果使用 Stage 2 150k Dream checkpoint、Dream 两步 masked decode、SenSE enhancement FT 的 9000-step CFM、默认 8-step CFM sampling、noisy Mel 条件、token-only CFG 和 `gamma=0.5`。其 AATC 指标为 `3.513/4.148/3.285/4.216/79.08/0.683`，URGENT 指标为 `3.477/4.093/3.225/4.042/80.61/0.640`，与论文 Table 2 的 TIMUSE 行一致。`cfm_clean24k_ft_winner` 是另一套 32-step Dream decode 结果，不能作为论文表格对应结果。

这里存在一个需要明确保留的训练/推理差异：严格 enhancement FT 的 `cond_drop_prob=0`，所以该 FT 阶段没有随机采样 CFG null 样本；但论文对齐推理仍显式计算 conditional/null 两个 flow，并使用 token-only CFG。该 null 分支主要依赖 SenSE Base 初始化时继承的条件丢弃路径，且当前训练代码的 `cond_drop_prob>0` 分支是同时丢 clean/noisy/text 条件，不等价于 token-only（保留 noisy Mel、只丢 token）。因此这个结果应描述为“严格 FT 权重上的推理 CFG”，不能表述为“经过 token-only CFG 训练的 CFM”。

仓库随后还固定 Dream checkpoint，只改变 CFM NFE steps，形成：

```text
runs/inference_urgent26_nonblind_{a800_cfm,coldstart_cfm,coldstart_bridge,
  hotstart_cfm,legacy_input_hotstart}_steps{1,2,4,8,32}
```

这些是速度/采样步数对照，不是重新训练。

推理时两个“步数”要分开记录：`--steps` 控制 Dream 的 masked token 迭代，`--sense-nfe-step` 控制 CFM 的 ODE/NFE 采样步数。当前 `scripts/infer_batch.py` 的默认值分别是 Dream 侧由运行命令给定、CFM 侧 8；改变 CFM 采样步数不会改变 Dream checkpoint 或训练过程。

### 5.2 CFG/null 分支必须区分

当前 vendored CFM 支持：

- `token_and_noisy`：null 分支同时丢 S3 token、clean condition、noisy Mel；这是旧 SenSE 行为，也是当前默认值。
- `token_only`：null 分支只丢语义 token 和 clean condition，保留 noisy Mel；这是 2026-09-12 后新增的实验选项，与论文文字描述一致。

公式均为 `v_guided = v_cond + gamma * (v_cond - v_null)`，所以 `gamma=0.5` 是 guidance strength，不是“丢条件概率”。推理时 null 分支是每个 ODE step 都显式计算，不做随机丢弃。

论文写的是 **token-only、gamma=0.5、8 CFM steps**；但历史 A800 使用的 `$SENSE/src/sense/model/cfm.py` 仍是 `drop_audio_cond=True, drop_noisy_audio_cond=True, drop_text=True` 的 all-null/legacy 分支，命令也没有 `token_only` 参数。因而：

1. 论文报告的推理语义与旧 A800 代码存在实现差异；
2. 历史 `cfm_clean24k_ft_winner` 的 summary 通常没有 `sense_cfg_null_mode`，应按旧默认 `token_and_noisy` 理解；
3. 后来的 `*_cfg_token_only` 目录才明确记录 `sense_cfg_null_mode=token_only`；
4. 论文没有报告 CFM 训练 `cond_drop_prob`，不能把论文的 instruction dropout `10%` 或 fully-masked `10%` 当成 CFM CFG dropout。

## 6. 数据集与评测实验

| 类型 | 数据规模/路径 | 主要输出 |
| --- | --- | --- |
| URGENT 2026 non-blind | `dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/noisy/0`，1023 条；clean 目录用于 CAcc/SpkSim | `eval/_dnsmos.json`、`_utmos.json`、`_nisqa.json`、`urgent2026_spksim.json`、`wavlm_large_sim.json` |
| AATC 2025 | `dataset/aatc_testset_v1_release/noisy`，300 条 | DNSMOS/NISQA/SpkSim，以及 clean-ASR 复用后的 `delta_cacc` |
| DNS/VoiceBank 等历史集 | `runs/.../dns_2020_test_set_*`、旧 `evals/` | 早期音质和代理指标，不能与 URGENT 1023 条直接横比 |
| Oracle-token CFM | CFM 使用 clean 音频的 GT S3 token，跳过 Dream | 用于隔离 CFM 本身；`SenSE/outputs_oracle_gt_token` 和 `SenSE/ckpts/.../eval` |
| CFM condition ablation | noisy Mel、oracle clean Mel、pretrained/FT/scratch CFM 组合 | 用于区分 token 预测误差、CFM 解码能力和声学条件泄漏 |

主要指标含义：DNSMOS（SIG/BAK/OVRL）、NISQA（质量）、CAcc/Delta-CAcc（内容）、RawNet3 或 WavLM 相似度（说话人保持）。训练 loss 不能替代这些系统级指标。

## 7. 性能/工程实验（不属于质量基线）

历史迁移和性能定位使用过 `runs/cfm_debug_*`、`runs/cfm_timing_*`、`runs/debug_infer_*`、`runs/debug_cfm_threads_20260920/t{1,4,8,32,64}`、Ascend smoke 和 DDP smoke。这些名称是历史记录；2026-11-06 已按用户要求清理现存的独立临时产物，实际删除与权限未完成项见[清理记录](SMOKE_CLEANUP_20261106.md)。

- 当前 Ascend 主路径在 NPU 上执行 Mel/STFT、S3 tokenizer/量化和模型计算；CPU 线程主要服务音频解码、DataLoader 与元数据处理。
- 已记录 4 NPU 线程对照：1 线程约 2.51 s/update，4 线程约 1.87 s，8 线程约 1.84 s，32/64 线程反而变慢。
- 正式 Ascend 训练默认建议 `CFM_CPU_THREADS=4`/NPU；这些 timing、smoke、断点续训和 VC 提交实验不应当作为模型效果对比。

## 8. 复现实验时的推荐标注

为了避免再次把不同基线混在一起，实验名建议同时写清：

```text
<Dream语义分支>__<CFM权重/训练方式>__<CFM步数>__<cfg strength>__<null mode>__<数据集>
```

例如：

```text
whisper_lora64_s2_150k__cfm_ft_9000__nfe8__cfg0.5__legacy_null__urgent_nonblind
whisper_lora64_s2_150k__cfm_ft_9000__nfe8__cfg0.5__token_only__urgent_nonblind
```

当前能确定的“论文文字配置”是第二种 null mode；当前历史 A800 主结果能确定的是第一种 null mode。二者必须分目录、分 summary、分指标保存。

## 9. 关键证据索引

- [TIMUSE 论文 CFM FT9k + Clean GT S3 补测](TIMUSE_PAPER_GT_S3_URGENT_20261129.md)：VC 单 task 两卡，论文 token-only CFG=0.5、CFM 8 步，完整 URGENT2026 1023 条，自动衔接质量与 ASR 评测。
- [TIMUSE 论文 Clean GT S3 幅度修复重测](TIMUSE_PAPER_GT_S3_RAW_GAIN_20261129.md)：保留 noisy 原始幅度，替代上项 peak-normalized 补测作为主结果；VC 两卡，CFM 8 步，完整质量及 ASR 评测。
- [自训 S3 CFM60k Clean GT 核查](S3_CFM60K_GT_GAIN_AUDIT_20261129.md)：旧 token 原始幅度可逐样本复现；当前 fresh-token 管线使 10 条中 2.9002% token 改变，已完成同样本评分。
- [自训 S3 CFM60k Clean GT 修复管线全量重测](S3_CFM60K_CLEAN_GT_FIXED_20261129.md)：本地 NPU7 已完成 1023 条推理及完整质量/ASR，CFM8/CFG0.5/token_and_noisy。OVRL=2.986、UTMOS=2.202、NISQA=3.356、CAcc=0.9109、WER=0.1709、CER=0.0891；与旧 GT 几乎不变，此前处理调整未解释感知指标差距。
- [Clean GT / Dream 两步 NISQA 大差距试听](CLEAN_GT_NISQA_EXAMPLES_20261130.md)：两模型平均差值前三为 348、984、296；已导出 18 路原始音频、自包含试听页、GT/ASR 文本及 token 使用核查。暂未发现明显的 token 接线错误，尚未确认差距根因。
- [Clean GT 与训练 S3 前端实测](S3_GT_TRAINING_TOKEN_PARITY_20261130.md)：本地 NPU7，6 条/8 窗/2336 token，一致率 99.8716%；3 个差异分别来自裁剪/重采样顺序和重采样设备，统一后 100% 一致；混合 batch 无差异，348/296 两条极端 NISQA 样例 token 完全相同。

- 外部流式增强基线：[100 ms 增量验证记录](GSE_STREAMING_100MS_20261128.md)。本地 0–3 卡四组各 10 条 URGENT + 4 条边界输入全部通过 CPU/NPU 对照；修复 RT-SEMamba 精确 GELU 差异，当前 RTF 仍大于 1。保留历史离线结果。
- 外部流式增强基线全量运行：[URGENT2026 1023 条、100 ms 增量推理](GSE_STREAMING_URGENT1023_20261129.md)。2026-11-29 用户授权本地 0/1/2/3 卡分别运行 Stream.FM、Real-time RE-USE、RT-SEMamba KD1/KD8；使用已验证的 CPU DSP + NPU 网络路径。
- 论文：`icassp_paper/gyw论文.pdf`，第 2 页 §2.2--2.4，第 3 页 §3.1.1--3.1.3。
- Dream 主线说明：`../docs/PROJECT_OVERVIEW.md`。
- CFM/A800 记录：`FINAL_CFM_TRAINING.md`。
- URGENT CFM/Bridge 输出：`RESULTS_SUMMARY_URGENT_20260922.md`。
- CFM 源码：`third_party/sense/model/cfm.py`、`scripts/sense_hotstart_arch.py`。
- 推理参数：`scripts/infer_batch.py`、`enhance_dream/sense_flow_decoder.py`。
- SenSE 原始配置：`../SenSE/src/sense/configs/SenSE_CFM_Enhancement_FT*.yaml`、`..._Scratch.yaml`。
- 历史完整推理：`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/`。
