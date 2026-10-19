# Dream-GSR：基于 Dream 的语音修复/增强工程

> 路径更新于 2026-09-17，当前为昇腾服务器。代码、数据和权重目录见
> [docs/LOCAL_PATHS.md](docs/LOCAL_PATHS.md)；下面的训练统计与实验结论保留原实验记录。仓库内其他文档（如
> docs/MODEL_DOWNLOADS.md、docs/VARIABLE_LENGTH.md）若与本文件或实际 configs 不一致，以本文件、
> configs/*.yaml 与 runs/*/run_metadata.json 为准。

第一次了解项目建议先读 [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md)，其中按数据准备、
Stage 1、Stage 2、推理和评测概括了当前主线及核心参数。

项目说明集中在 `docs/`；实验登记、CFM 训练记录和已完成评测结果集中在
`experiment_docs/`。其中当前 URGENT CFM/Bridge 输出见
[experiment_docs/RESULTS_SUMMARY_URGENT_20260922.md](experiment_docs/RESULTS_SUMMARY_URGENT_20260922.md)。
最新两组 CFM 70k 与 Transfusion 30k 的 URGENT 推理、评分和作业记录见
[2026-10-14 评测记录](experiment_docs/URGENT_70K_TRANSFUSION_30K_20261014.md)。
同三组 CFM 的 clean-S3 条件诊断见
[clean-S3 对照记录](experiment_docs/URGENT_CLEAN_S3_CFM_20261014.md)。

新的 CFM、Bridge 和 Transfusion 训练入口统一使用
[`configs/data/emilia_ovrl340_noise_full.yaml`](configs/data/emilia_ovrl340_noise_full.yaml)：
clean 为 DNSMOS OVRL >3.40 的 Emilia，噪声为 DNS、DEMAND、ESC-US 和 Sound of Traffic，
并使用 DNS RIR。数据登记和历史配方归档见
[`docs/DATASET_INVENTORY_20261016.md`](docs/DATASET_INVENTORY_20261016.md)与
[`configs/data/README.md`](configs/data/README.md)。2026-10-08 之前的 Emilia+MLS、旧 clean
和噪声配方仅保留在实验文档中用于复现。
Dream-7B Transfusion 已于 2026-10-19 启动单机 8 NPU 的 balanced → hard 正式训练：
Stage 1 为 30,000 次更新，Stage 2 新增 60,000 次更新，累计 90,000 次。
当前使用 acoustic-only 配置，冻结 Dream/TIMUSE 语义分支，训练 28 层声学分支。
正式配置、FlashAttention 算子审计、NPU 前端放置和测速结果见
[Dream 30k/60k 训练记录](experiment_docs/TRANSFUSION_DREAM7B_30K60K_10S_NPU_20261019.md)。
两阶段均复用 CFM 的数据集和动态帧采样器：clean source 按 canonical duration index
的保留时长加权，源内文件有放回采样，长语音随机裁至 10 秒；每个 65,536 条采样窗口
按时长排序、按含 padding 的帧预算组 batch，再打乱 batch 和批内顺序。
当前 Dream 每卡上限 38,400 帧、128 条样本，标准 CFM/Qwen 配置每卡上限 76,800 帧；
这个显存适配差异意味着相同步数的音频预算不同。当前 8 卡不做梯度累积或内部微批拆分。
2026-10-08 停止于 update 185 的早期 Transfusion 实验保留在
[历史训练记录](experiment_docs/TRANSFUSION_10S_DIRECT_BATCH_20261008.md)。

原始 CFM 也已接入 canonical Emilia 数据及 balanced → hard 退化流程，采用最长 10 秒的
时长排序动态帧 batch，配置和登记见
[Emilia + full-noise CFM 记录](experiment_docs/CFM_EMILIA_ESCUS_TRAFFIC_28X1024_20261018.md)。
更早的 Emilia+MLS 和逐条等概率抽样 CFM 配方仅保留作历史复现。

后续双阶段训练必须选择 `20k_40k`（Stage 1 20k + Stage 2 新增 40k）或
`30k_60k`（Stage 1 30k + Stage 2 新增 60k）。代码会在交互终端询问；VC
非交互任务必须显式传 `--step-plan`。两套方案的各阶段名义/有效帧数及不同卡数
适配公式见 [`experiment_docs/TRAINING_STEP_PLANS_20261019.md`](experiment_docs/TRAINING_STEP_PLANS_20261019.md)。

## 1. 项目简介

Dream-GSR 用 Dream（diffusion language model）作为生成基座做可控语音修复/增强：
输入 degraded 语音（可附带一段自然语言复原指令），输出 clean speech 对应的
WavTokenizer token 序列，推理时再把预测的 code 解码成 24 kHz 音频。

当前阶段不是从零做任意音频生成，而是训练一个可控 restoration/enhancement 模型：

- 输入：degraded 48k 语音 + 可选 text prompt
- 条件：48k log-Mel（50 Hz）+ 冻结 WavLM-large 语义（内部 16k）+ transformer 融合
- 目标：clean speech 的 WavTokenizer code（24 kHz、75 token/s、4096 词表单码本）
- 训练：masked token prediction，只对 clean audio span 中被 mask 的位置计算交叉熵

两个模型架构并存：

- dream_lora（plus，主模型）：Dream-v0-Instruct-7B + WavLM-large + 50 Hz
  transformer fusion + LoRA，文本 prompt 与音频目标都走 Dream 词表。
- native_audio_dlm：scratch 纯音频 DLM（约 145M 可训练），无 Dream 与文本词表，
  保留相同的条件编码器和 4096 个 WavTokenizer token，作为同数据/同退化下的对照。

## 2. 当前状态一览（2026-08-05）

当前目录已统一到昇腾服务器，以下数量是原实验统计；训练清单已适配当前数据目录：

- 数据根：/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset
- 训练实际加载：clean 958,109、noise 93,750、RIR 74,006
  （见 runs/*/run_metadata.json；docs/DATASETS.md 是扫描统计口径）
- 外部权重实际在 /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints
  （Dream-v0-Instruct-7B / Dream-v0-Base-7B、wavlm-large / wavlm-base-plus、
  WavTokenizer small v1 与 large v2）

已完成的训练运行（/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/）：

| 运行 | 配置 | WavTokenizer | 进度 |
| --- | --- | --- | --- |
| mel_wavlm50_transformer_instruct_wavlmlarge_lora_48k_shift_fp32 | train_5090_plus.yaml | Small 320/24k/4096 | 150k 完成（plus 基线） |
| mel_wavlm50_transformer_instruct_wavlmlarge_lora_48k_stage2_strong | train_5090_plus_stage2_strong.yaml | Small | 220k 完成（强化退化链） |
| mel_wavlm50_transformer_instruct_wavlmlarge_wtlarge_v2_stage1_100k | train_V2_stage1.yaml | Large v2 | 100k 完成（large WavTokenizer 主模型） |
| native_audio_dlm_144m_* | train_native_audio_dlm(_continue).yaml | Small | 续训至 120k |

已完成的评估资产：

- VoiceBank-DEMAND 真实 noisy 全量 824 条相对评测（DNSMOS / NISQA / SI-SDR 等）
- 80 行 Small/Large WavTokenizer roundtrip 审计（40 VoiceBank + 20 EARS + 20
  Expresso，含 provenance 校验）
- 多组听音 UI 目录（/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/evals/）

关键结论（详见第 10 节）：token 指标不能当音质判据；Large tokenizer 是否全面
换用需要代表性听感验证。

## 3. 核心设计

整体路径：

    clean 48k（峰值归一化 + 固定 3 秒裁剪/补零）
      -> 在线退化 degraded_48
      -> 条件编码器
           MelAcousticEncoder：48k log-Mel，hop=960，50 Hz
           WavLMSemanticEncoder：内部转 16k，冻结 WavLM-large
           FusionConditionEncoder：transformer 融合，对齐到 target 长度
      -> text prompt -> Dream tokenizer（dream_lora）
      -> clean 48k 降采样到 24k -> WavTokenizer encode -> clean code ids
      -> Dream masked token CE 训练
      -> 推理：预测 code ids -> WavTokenizer decode -> restored 24k

采样率分工：

    数据读取 / 在线退化 / Mel 条件：48 kHz
    Mel 条件帧率：50 Hz（hop 960）；WavLM 语义分支内部 16 kHz
    WavTokenizer 目标/输出：24 kHz，75 token/s（3 秒约 225 个 token）

注意：本仓库早期 README 描述的是 75 Hz + gated_mlp 的旧默认。当前主配置
（train_5090_plus.yaml 及继承它的配置）是 50 Hz + wavlm_native 时间对齐 +
transformer fusion。

## 4. 模型结构

### 4.1 DreamAudioEnhancer（dream_lora 主模型）

代码：enhance_dream/dream_audio_adapter.py

- 加载 Dream tokenizer 与 backbone，扩展词表：4096 个 audio token、指令/条件/clean
  边界 token、task_restore、mask token。
- 用 FusionConditionEncoder 把 degraded 波形编成 Dream hidden-size 的 condition
  prefix。
- prompt 文本作为 instruction tokens；clean WavTokenizer codes 映射为 audio token ids。
- 对 clean audio span 做 masked token prediction，独立 audio_output_head
  （hidden -> 4096）输出 code id。
- plus 使用 shift logits for next token（Dream 式对齐）；loss 只算被 mask 的位置。
- 训练时 Dream backbone 走 LoRA（r=32、alpha=64、dropout 0.05、all-linear），
  同时训练条件编码器与音频 embeddings/head。

训练 packed sequence 概念：

    <|task_restore|>
    <|begin_of_instruction|> prompt text <|end_of_instruction|>
    <|begin_of_condition|> condition embeddings <|end_of_condition|>
    <|begin_of_clean_audio|> masked clean audio tokens <|end_of_clean_audio|>

### 4.2 条件编码器

代码：enhance_dream/condition_encoder.py

- MelAcousticEncoder：48k log-Mel，n_fft=2048、hop=960（50 Hz）、n_mels=128。
- WavLMSemanticEncoder：内部 16k，冻结 WavLM-large，projector 映射到 Dream hidden。
- FusionConditionEncoder：transformer 融合，2 层、hidden 1024、8 头、FFN 4096，
  condition_dropout 0.05。

### 4.3 WavTokenizer（Small v1 vs Large v2）

代码：enhance_dream/wavtokenizer_codec.py

- 24 kHz、75 token/s、单码本 4096，bandwidth_id=0，编码/解码都冻结。
- Small：WavTokenizer_small_320_24k_4096.ckpt（约 1.5 GB）。
- Large v2：wavtokenizer_large_speech_320_v2.ckpt（约 1.7 GB），来自
  novateur/WavTokenizer-large-speech-75token。
- 注意：vendored 的 large_speech_320_24k_4096.yaml 与官方
  small_speech_320_24k_4096.yaml 内容一致，即 Small/Large 是同一架构的预训练
  权重差异，不是网络结构差异。

### 4.4 NativeAudioDLM（144M scratch）

代码：enhance_dream/native_audio_dlm.py

- RMSNorm、RoPE、GQA、SwiGLU、双向 SDPA，audio-only embeddings/head；保留相同的
  条件编码器与 mask 训练。
- 实测可训练参数 145,031,168（plus 为 144,407,808，差 0.43%）。
- 训练时用 direct-position logits（与 plus 的 shift 不同）；eval_gsr.py 会按架构
  分支处理。
- 验证同时报告 0.50 / 0.95 / 1.00 三档 mask ratio。

## 5. 实验矩阵与配置

configs/ 下当前存在的配置：

| 配置 | 说明 |
| --- | --- |
| train_5090_plus.yaml | 主模型默认：Instruct-7B + WavLM-large + 50 Hz transformer fusion + Small tokenizer + LoRA；plus 基线与 stage2 的基础 |
| train_V2_stage1.yaml | extends plus：换成 WavTokenizer Large v2，stage1 弱退化 + codec/丢包/mic，100k，验证 0.50/0.95/1.00 |
| train_5090_plus_stage2_strong.yaml | extends plus：强化退化链（噪声/混响/削波/低通/降采样/动态 EQ），220k |
| train_native_audio_dlm.yaml | native 144M scratch，数据/退化/codec 与 plus 一致，无文本 prompt |
| train_native_audio_dlm_continue.yaml | extends native：大 batch 续训 |
| train_5090_fast.yaml | 早期快速基线：Base-7B + wavlm-base-plus + gated_mlp 75 Hz，用于早期评测/RTF benchmark |
| train_varlen_s3_sense_packet.yaml | S3 变长+分桶+packet loss+更宽 SNR；见 [docs/VARIABLE_LENGTH.md](docs/VARIABLE_LENGTH.md) |
| train_varlen_s3_sense_v2_stage1.yaml | V2 场景化退化 Stage 1（balanced） |
| train_varlen_s3_sense_16k_wavlm_lw_lora64_stage1.yaml | 16 kHz S3 Stage 1：冻结 WavLM-Large + 24 层可学习权重 + MLP + Dream LoRA r64；SenSE 仍以 24 kHz 解码 |
| train_varlen_s3_sense_16k_wavlm_lw_lora64_stage2.yaml | 上述模型的 Stage 2（50k→150k 续训，使用严格 16 kHz 的 hard-tail 退化策略） |
| train_varlen_s3_sense_v2_stage2.yaml | V2 Stage 2（50k→150k 续训，加入 8% hard tail）；见 [docs/V2_DEGRADATION.md](docs/V2_DEGRADATION.md) |
| train_en75_mls25.yaml / train_s3_sense.yaml | 当前主实验：en75+mls25；WavTokenizer / S3；可加 `--variable-length` 开变长 |

变长训练开关与注意点见 **[docs/VARIABLE_LENGTH.md](docs/VARIABLE_LENGTH.md)**（默认仍是固定秒数裁剪）。

plus 主模型参数实测（run_metadata.json / parameter_summary.json）：

| 模块 | 总量 | 可训练 |
| --- | --- | --- |
| Dream backbone（含 LoRA） | 7.72B | 80.74M |
| 条件编码器 | 349.7M | 34.26M |
| audio embeddings / output head | 各 14.68M | 各 14.68M |
| custom tokens | 46.6K | 46.6K |
| 合计 | 8.10B | 144.4M（1.78%） |

关键训练设置（plus 系）：48 kHz、3 秒、global batch 32（4 卡 x batch 2 x
grad accum 4）、LR 1e-5 cosine（1000 warmup、min_lr 0.1）、weight decay 0、
grad clip 1.0、bf16 计算 + trainable fp32、seed 42；native 为 LR 3e-4 / 1e-4
续训、weight decay 0.1。

Mask 策略：cosine mask ratio [0.15, 0.95]，mixed（random/span 5-50），
mask_full_prob 0.10（stage2 0.30）；stage1-large 验证 0.50/0.95/1.00，其余默认 0.95。

## 6. 数据与在线退化

数据系统在 online_degrade_pairs/，详细说明见 online_degrade_pairs/README.md。

数据源（当前已迁移语料位于 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset`）：

- clean：LibriTTS_R（train-clean-100/360/other-500）、HiFiTTS2、Hi-Fi TTS v0、
  VCTK、VB-Demand clean
- noise：DNS5 fullband、DEMAND 48k、DESED soundbank
- rir：RIRS real/simulated、GTU-RIR train
- valid：/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/bench/111-talkers-testdata/wavs（固定验证集）

在线退化（AudioDegrader）：

    dynamic_eq / reverb（RIR 卷积）/ noise（随机 SNR）/ clip / lowpass / downsample
    stage1：noise 0.6（SNR 5-25 dB）、reverb 0.4、clip 0.3、lowpass 0.3、
            downsample 0.2、dynamic_eq 0.4，最多 4 种叠加
    stage1-large 额外：codec 0.15（mp3_24k/opus_16k/mulaw_8k/pcm_6bit_16k）、
            packet loss 0.10（2-10%，burst <=200 ms）、microphone 0.20
    stage2：概率与强度整体提高（如 noise 0.8、SNR 0-20 dB、max 5 种）

Prompt 系统：prompt_library.json（24 buckets / 31680 条），由 degrade_info 的
applied 列表决定 bucket，multi prompt 动态描述真实叠加的退化；风格概率
primary 55% / alt 25% / professional 20%，prompt dropout 0.1、generic 0.1、
scene 0.7。DEMAND 目录提供场景标签，GTU-RIR 的 all_records.txt 提供房间/RT60
粗标签。

## 7. 快速开始

### 7.1 环境

用训练环境，不要用系统 python3（缺 torch 等依赖）：

    cd /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
    source scripts/env.sh
    PY=python

### 7.2 权重

外部权重实际路径以各 config 的 wavtokenizer_ckpt / dream_path / wavlm_path 为准，
当前在：

    /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/models/Dream-v0-Instruct-7B（主模型）
    /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/models/Dream-v0-Base-7B（fast 基线）
    /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/WavLM-Large.pt（主配置）
    /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/WavTokenizer-large-speech-75token/（large v2 ckpt）

权重路径以各 config 为准；已存在的权重通过共享 checkpoint 目录的软链接访问。
Base-7B、WavLM-base-plus 与 Small WavTokenizer 属于历史基线，目前没有对应本地权重。
模型目录与核验命令见 docs/MODEL_DOWNLOADS.md。

### 7.3 数据就绪检查

    $PY scripts/prebuild_filelist_cache.py --config configs/train_5090_plus.yaml --refresh
    $PY scripts/check_readiness.py --config configs/train_5090_plus.yaml

未知 YAML key 会被 train.py 拒绝，改配置后立即用上面命令解析验证。

### 7.4 训练

注意：scripts/train.sh 的默认 CONFIG 仍指向已不存在的 configs/train_local.yaml，
请始终显式指定 CONFIG。

    CONFIG=configs/train_V2_stage1.yaml PYTHON=$PY bash scripts/train.sh

4 卡 LoRA（plus 系）：

    CONFIG=configs/train_5090_plus.yaml PYTHON=$PY \
    CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_PROCESSES=4 \
    BATCH_SIZE=2 GRAD_ACCUM_STEPS=4 bash scripts/train.sh

native：

    CONFIG=configs/train_native_audio_dlm.yaml PYTHON=$PY bash scripts/train.sh

16 kHz WavLM layer-weighting + Dream LoRA r64（Stage 1）：

    accelerate launch train.py --config configs/train_varlen_s3_sense_16k_wavlm_lw_lora64_stage1.yaml

Stage 2 从 Stage 1 的 50k checkpoint 续训：

    accelerate launch train.py \
      --config configs/train_varlen_s3_sense_16k_wavlm_lw_lora64_stage2.yaml \
      --resume runs/train_s3_sense_16k_wavlm_layerweighted_lora64/latest.pt

SE + 辅助 ASR 多任务配置：

    CONFIG=configs/train_varlen_s3_sense_v2_stage1_asr.yaml PYTHON=$PY bash scripts/train.sh
    CONFIG=configs/train_varlen_s3_sense_v2_stage2_asr.yaml PYTHON=$PY bash scripts/train.sh

默认每个样本以 `asr_probability=0.20` 独立采样任务。SE 保持最长 10 秒，ASR
在线过滤到最长 15 秒且不裁剪；GigaSpeech 不追加失真，其他 ASR 数据复用训练
degradation pipeline。ASR 使用独立 instruction pool 和 Dream 原始文本词表，不增加
task token、CTC head 或新的可训练参数。当前两个 ASR stage 配置中的 SE 数据按
英语 : AISHELL-3 中文 : MLS = 6 : 1 : 2 采样；ASR 数据池使用独立的
英语 40% / MLS 40% / 中文或混合 20% 配比，其中 AISHELL-3 与 ESD
按 4 : 1 采样。

单进程 smoke（会实际加载 Dream/WavTokenizer/WavLM，显存开销大）：

    DISTRIBUTED=0 MAX_STEPS=1 BATCH_SIZE=1 NUM_WORKERS=0 \
    CONFIG=configs/train_5090_plus.yaml PYTHON=$PY bash scripts/train.sh

临时覆盖模型路径/数据路径/退化参数都可用环境变量，见 scripts/train.sh 开头。

### 7.5 推理与评估

    $PY scripts/eval_gsr.py --limit 20 \
      --checkpoint /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/<run_name>/latest.pt \
      --steps 32 \
      --output-dir /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/evals/my_eval

## 8. 评估体系

### 8.1 听音 UI

    $PY scripts/eval_ui_server.py \
      --eval-dir /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/evals/compare_111talkers_20_native30k_plus210k_baseline150k \
      --host 0.0.0.0 --port 6008

- 支持多 restore 对比、波形/频谱图、DNSMOS/NISQA/PESQ/STOI 等指标卡、prompt 与
  退化参数查看。
- 端口按 AutoDL 映射习惯 6006/6008；用 curl http://127.0.0.1:<port>/api/index
  验证服务，不要只看进程存在。
- 评测目录被移动/复制后，manifest.jsonl 里的 clean/degraded/restored 路径可能
  失效（GET /audio 404），需要重生成或修复路径。

### 8.2 tokenizer roundtrip 审计

scripts/eval_tokenizer_roundtrip.py + scripts/build_roundtrip_audit_manifest.py：

- 按训练前处理（峰值归一化 + 固定 3 秒裁剪）生成 clean/degraded/roundtrip 对比，
  写 provenance 侧车文件（clean SHA-256、tokenizer 配置 hash、checkpoint 元数据、
  采样率、bandwidth id），避免缓存标签与真实 checkpoint 不符。
- 历史结论：80 行审计中旧 Small 与全新 Small 80/80 字节一致；Large 在 VoiceBank
  匹配样本 SI-SDR 明显更好（1.48 vs -3.91 dB），但 EARS/Expresso 非一致更优。

### 8.3 客观指标与 benchmark

- 非侵入式：DNSMOS（GPU ONNX）、NISQA、SCOREQ、UTMOS、SRMR，入口
  scripts/score_dnsmos.py、scripts/score_perceptual_quality.py、
  scripts/eval_nonintrusive_quality.py。
- 相对指标：PESQ/STOI/ESTOI/SI-SDR/LSD/MRSTFT 等，入口 scripts/eval_gsr.py 与
  scripts/benchmark_eval_ui.py。
- 推理 RTF：scripts/benchmark_inference.py（详见 docs/METRICS.md）。

### 8.4 VoiceBank-DEMAND 824 全量（2026-08-03，非侵入式代理）

来源：evals/compare_latest_native_voicebank_full824（824 条真实 noisy 配对；
数值越高越好）：

| 输出 | DNSMOS OVRL | NISQA MOS |
| --- | ---: | ---: |
| degraded 输入 | 2.528 | 2.686 |
| baseline_150k（plus small 150k） | 2.901 | 3.494 |
| plus_210k_strong（plus small 220k） | 2.991 | 3.669 |
| native_120k | 3.033 | 3.888 |
| clean -> tokenizer roundtrip（上限参考） | 3.008 | 4.093 |

注意：这是非侵入式代理指标，不替代听感；生成输出与参考对齐后 SI-SDR 显著为负，
不要用 SI-SDR 判断迭代生成质量。

### 8.5 运行推理（batch 增强）

入口 `scripts/infer_batch.py`。它会按训练时的 `build_enhancer → freeze/LoRA →
load_trainable_state` 方式加载 `runs/<run>/config.json` + checkpoint，然后对
`--input-dir` 下的音频做 32 步迭代 masked-token 恢复（3s 滑窗 + 1s 交叉淡化）。

- 大显存 GPU（如 A800 80GB），单卡直接跑：
  ```
  python scripts/infer_batch.py \
    --run-dir runs/train_en+mls_lora_24k \
    --input-dir /path/to/noisy --output-dir outputs/xxx \
    --device cuda:0
  ```
- 小显存 GPU（如本 debug 节点 2× RTX 2080 Ti 11GB）：Dream-7B bf16 基础权重约
  14GB，单卡放不下；用 `--device-map auto` 把模型用 accelerate.device_map 分片到
  **所有可见 GPU**（全部在 GPU 上、无 CPU 卸载），适配器模块固定在 `--device` 上：
  ```
  CUDA_VISIBLE_DEVICES=1,3 python scripts/infer_batch.py \
    --run-dir runs/train_en+mls_lora_24k \
    --input-dir /path/to/noisy --output-dir outputs/xxx \
    --device-map auto --device cuda:0
  ```
  加载路径与逐字节结果和单卡一致（实测相同输入输出完全相等）。

输出为 24kHz（WavTokenizer codec 采样率），附 manifest.jsonl / summary.json。

## 9. 目录结构

新增独立的 [Qwen3 Transfusion GSE](docs/TRANSFUSION_GSE.md) 训练与推理链路：
双 Qwen3 语义/声学分支、NTP + flow matching、独立学习率和三种语义条件模式。
新增可选 noisy Mel 序列前缀，FM 仅监督 flow 段；关闭 noisy Mel 仍保留 S3/Whisper 条件。
推荐使用 `configs/transfusion/qwen3_06b_prefix.yaml`；前缀版本验收见
[前缀实验记录](experiment_docs/TRANSFUSION_PREFIX_ASCEND_20261007.md)。
当前前缀配置已启用 FM 经语义 K/V 联合反传，语义参数接收 NTP + FM 梯度；
修正后的验证见 [联合训练记录](experiment_docs/TRANSFUSION_JOINT_ASCEND_20261007.md)。
当前两个前缀配置已接入 Emilia 六语种，并对旧 clean 来源严格要求 DNSMOS OVRL > 3.40；
噪声加入 ESC-50，并按类别和语音检测排除人声相关内容，噪声不做 DNSMOS 质量筛选。
数据量、语种分类和加载验证见 [数据整合记录](experiment_docs/TRANSFUSION_DATA_EMILIA_20261008.md)。
配置位于 `configs/transfusion/`；昇腾验收见
[实验记录](experiment_docs/TRANSFUSION_ASCEND_20261007.md)。

    Dream_GSR/
      train.py                     # 主训练脚本（--model-arch: dream_lora | native_audio_dlm）
      configs/                     # 6 个训练配置（见第 5 节）
      enhance_dream/
        dream_audio_adapter.py     # plus 主模型 wrapper
        native_audio_dlm.py        # scratch 纯音频 DLM
        condition_encoder.py       # Mel / WavLM / fusion
        diffusion_mask.py          # random/span/mixed mask
        wavtokenizer_codec.py      # WavTokenizer 封装
        infer_demo.py / train_step_demo.py
      online_degrade_pairs/        # 数据构造：dataset/degrader/prompt（README.md 有中文说明）
      scripts/                     # 训练/检查/评估/UI/benchmark 脚本
      third_party/wavtokenizer/    # vendored WavTokenizer 源码与配置
      cache/filelists/             # 文件清单缓存
      docs/                         # 项目、数据、路径、指标和工程说明
      experiment_docs/              # 实验登记、训练记录和评测结果

## 10. 已确认的结论与注意事项

- 训练 loss 只是 4096 类 masked audio-token CE（ignore_index=-100），没有
  波形/STFT/Mel/SI-SDR/感知/ASR 辅助 loss；teacher-forced token 指标不能当
  音质结论。
- plus 用 shift logits，native 用 direct-position logits；eval 脚本按架构分支，
  不要混用 checkpoint。
- native 80k valid@0.95 = 7.72% vs plus 150k = 6.07% 是正信号，但不是替代结论：
  要用同一冻结验证集、相同 degraded 输入、固定 mask seed，并在 0.50/0.95/1.00
  三档比较。
- Small/Large tokenizer 是同架构不同预训练权重；换 tokenizer 需要单独验证，不要
  在评测里跨预处理/跨样本集比较（先做训练前处理对齐再做 A/B）。
- 音频写出优先 soundfile（torchaudio/TorchCodec 可能因 FFmpeg 缺失失败）。
- configs 与 README 有出入时，以 configs 与 runs/*/run_metadata.json 为准。

## 11. 路线图

短期：

- 用 large WavTokenizer 的固定评估集 + 听感验证，决定是否全面换用 Large。
- 把 large stage1 之后的强化退化阶段（对应 stage2 策略）跑起来。
- 完善固定评估集与听音报告生成。

中期：

- 事件级噪声标签、更细 RIR 标签；专业指标（PESQ/STOI/说话人相似度）接入 UI。
- FSDP/DeepSpeed 支持，为 full fine-tune 或更长音频做准备。

长期：

- 多说话人目标提取、复杂声场复原、中文 prompt 等。
