# Enhance-Dream Multicond

这是一个面向通用语音修复/增强的 Dream dLLM 多条件训练工程。当前阶段的核心目标是：用 Dream 这类 diffusion language model 作为推理与生成基座，用连续声学条件和语义条件约束模型，再让模型预测 clean speech 的离散 WavTokenizer audio tokens。

当前第一阶段重点不是从零做任意音频生成，而是训练一个可控的 restoration/enhancement 模型：给定 degraded speech、可选 text prompt，恢复 clean speech 的 WavTokenizer token 序列。

评测指标、SCOREQ/UTMOS/SRMR 入口和可复现的 RTF/延迟基准见
[`METRICS.md`](METRICS.md)。

## 当前核心设计

整体路径：

```text
原始 clean audio 读入 48k
  -> 在线退化生成 degraded_48
  -> degraded_48 进入条件编码器
       - MelAcousticEncoder: 48k log-Mel, 75Hz
       - WavLMSemanticEncoder: 内部转 16k, frozen WavLM
       - FusionConditionEncoder: 对齐到 WavTokenizer target length 后融合
  -> text prompt 进入 Dream tokenizer
  -> clean_48 downsample 到 24k
  -> WavTokenizer encode 得到 clean target code ids
  -> Dream masked token CE 训练
  -> 推理时预测 audio code ids，再由 WavTokenizer decode 成 restored audio
```

采样率分工：

```text
数据读取输出 / 在线退化 / Mel condition: 48 kHz
Mel hop length: 640 samples, 即 48000 / 640 = 75 Hz
WavLM semantic branch: 内部重采样到 16 kHz
WavTokenizer target/output: 24 kHz, 75 Hz code sequence
```

注意：LibriTTS_R 原始音频是 24 kHz，但不会改变 Mel Encoder 的 48 kHz 视野。`AudioFileDataset` 会把输入统一重采样到 `sample_rate=48000`，并在 metadata 中记录 `original_sample_rate/resampled`；后续在线退化和 Mel 条件都仍然在 48 kHz 上工作，clean target codes 再按 `codec_sample_rate=24000` 送入 WavTokenizer。

当前默认条件模式：

```text
condition_mode = mel_wavlm
semantic_backbone = wavlm
fusion_mode = gated_mlp
```

SPEAR 目前只保留接口占位，还没有接入实际 checkpoint/API。

## 目录结构

```text
enhance-dream-multicond/
  enhance_dream/
    condition_encoder.py       # Mel/WavLM/SPEAR placeholder/Fusion condition encoder
    dream_audio_adapter.py     # Dream audio adapter, prompt/condition/target packing, CE loss
    diffusion_mask.py          # random/span/mixed mask 策略
    wavtokenizer_codec.py      # WavTokenizer encode/decode wrapper
    infer_demo.py              # 推理 demo
    train_step_demo.py         # 轻量训练 step demo

  online_degrade_pairs/
    audio_file_dataset.py      # clean audio dataset, 48k 读入、重采样、裁剪
    audio_degrader.py          # 在线退化: noise/reverb/clip/lowpass/downsample/dynamic_eq
    pair_collator.py           # clean/degraded/prompt batch 构造
    prompt_sampler.py          # 根据 degrade_info 采样和填充 prompt
    prompt_library.json        # 结构化 prompt 库
    build_prompt_library.py    # prompt 库生成脚本
    README.md                  # 数据处理与 Prompt 系统中文说明

  scripts/
    env.sh
    train.sh                   # 默认训练入口，读取 configs/train_local.yaml，支持 4 卡 Accelerate LoRA
    download_models.sh         # Dream/WavLM/WavTokenizer 权重检查与下载
    scan_datasets.py           # 扫描 /home/qh/WorkPlace/qh/1_DATA 可用数据
    check_wavtokenizer_reconstruct.py

  configs/
    train_local.yaml           # 本机默认训练配置
    train_smoke.yaml           # 1 step smoke 配置

  train.py                     # 主训练脚本
  DATASETS.md                  # 本机可用数据集清单
  MODEL_DOWNLOADS.md           # 权重路径与下载说明
  README.md                    # 本文件
```

## 快速开始

先补齐权重：

```bash
cd /home/qh/WorkPlace/Dream-GSR
bash scripts/download_models.sh
```

如果直连 Hugging Face 很慢，可以用镜像端点：

```bash
HF_ENDPOINT=https://hf-mirror.com bash scripts/download_models.sh
```

默认训练入口：

```bash
cd /home/qh/WorkPlace/Dream-GSR
bash scripts/train.sh
```

`scripts/train.sh` 会在 8 卡启动前检查显存。默认要求每张被选中的 GPU 至少有 `20000 MiB` 空闲，避免某张卡被旧训练进程占住后，跑到 WavTokenizer/Dream 加载阶段才 OOM。

常用覆盖方式：

```bash
# 只使用指定的 8 张/若干张卡
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/train.sh

# 如果机器本身显存占用合理但阈值太高，可以调低
MIN_FREE_GPU_MB=18000 bash scripts/train.sh

# 临时跳过预检查
CHECK_GPUS=0 bash scripts/train.sh
```

如果检查显示某个 PID 占满显存，先确认它不是正在使用的任务，再结束对应进程。

`scripts/train.sh` 默认读取：

```text
configs/train_local.yaml
```

这个配置统一管理数据集、模型路径、训练参数、退化概率、prompt 参数和 wandb 日志。命令行参数仍然兼容，临时覆盖时可以这样写：

```bash
CONFIG=configs/train_smoke.yaml DISTRIBUTED=0 REPORT_TO=none bash scripts/train.sh
```

或直接调用 Python：

```bash
python train.py --config configs/train_local.yaml
```

### Wandb

`configs/train_local.yaml` 默认：

```yaml
report_to: wandb
wandb_project: dream-gsr
wandb_mode: online
```

训练时会记录：

```text
train/loss
train/lr
train/steps_per_sec
train/dataset_items
train/global_batch
train/trainable_params
```

每次运行还会在输出目录写入：

```text
/home/qh/WorkPlace/qh/Dream-GSR/runs/.../<run_name>/config.json
/home/qh/WorkPlace/qh/Dream-GSR/runs/.../<run_name>/run_metadata.json
```

`run_metadata.json` 会记录本次训练参数量、可训练比例、数据集路径与音频文件计数、模型权重路径、global batch 等启动信息。

不想联网记录时：

```bash
REPORT_TO=none bash scripts/train.sh
```

或：

```bash
WANDB_MODE=offline bash scripts/train.sh
```

## 模型结构

### DreamAudioEnhancer

`enhance_dream/dream_audio_adapter.py` 中的 `DreamAudioEnhancer` 是当前主模型 wrapper。

它做几件事：

1. 加载 Dream tokenizer 和 Dream backbone。
2. 给 tokenizer 增加音频相关 token：

```text
<|audio_0|> ... <|audio_4095|>
<|begin_of_instruction|> / <|end_of_instruction|>
<|begin_of_condition|> / <|end_of_condition|>
<|begin_of_clean_audio|> / <|end_of_clean_audio|>
<|task_restore|>
```

3. 用 `FusionConditionEncoder` 把 degraded waveform 编成 Dream hidden-size 的 condition prefix。
4. 把 text prompt tokenize 后作为 instruction tokens。
5. 把 clean WavTokenizer codes 转成 Dream tokenizer 内的 audio token ids。
6. 对 clean target audio token span 做 masked token prediction。
7. 使用独立的 `audio_output_head: hidden_size -> 4096` 预测 WavTokenizer code id。

训练 packed sequence 概念上是：

```text
<|task_restore|>
<|begin_of_instruction|> prompt text <|end_of_instruction|>
<|begin_of_condition|> condition embeddings <|end_of_condition|>
<|begin_of_clean_audio|> masked clean audio token embeddings <|end_of_clean_audio|>
```

Loss 只算 clean audio target span 里被 mask 的位置。

### Condition Encoder

`enhance_dream/condition_encoder.py` 中有三层：

- `MelAcousticEncoder`
  - 输入 degraded waveform。
  - 默认按 48k 计算 log-Mel。
  - 默认 `n_fft=2048, hop_length=640, n_mels=128`。
  - 输出 `[B, target_len, D_dream]`。

- `WavLMSemanticEncoder`
  - 输入 degraded waveform。
  - 内部重采样到 16k。
  - frozen WavLM 提取语义表征。
  - projector 映射到 Dream hidden size。
  - 输出对齐到 `[B, target_len, D_dream]`。

- `FusionConditionEncoder`
  - 支持 `mel`、`wavlm`、`mel_wavlm`。
  - 默认 `mel_wavlm + gated_mlp`。
  - `gated_mlp` 会对 acoustic/semantic 两路做门控融合。

## 数据构造系统

当前数据系统在 `online_degrade_pairs/`，详细说明见：

```text
online_degrade_pairs/README.md
```

简要流程：

```text
AudioFileDataset:
  clean audio -> 48k -> mono -> normalize -> random crop/pad

PairCollator:
  clean chunk -> AudioDegrader -> degraded chunk + degrade_info
  degrade_info -> DegradationPromptSampler -> text prompt

batch:
  clean          [B, C, T] 48k
  degraded       [B, C, T] 48k
  prompt         list[str]
  metadata       clean path/crop info
  degrade_info   applied degradations and source paths
  prompt_metadata prompt key/style/context
```

在线退化包括：

```text
dynamic_eq      随机动态均衡，模拟频响变化
reverb          RIR 卷积混响
noise           按随机 SNR 混入背景噪声
clip            削波失真
lowpass         高频缺失 / muffled / bandwidth loss
downsample      低采样率退化再升回 48k
```

默认使用的数据路径现在在 `configs/train_local.yaml` 中统一维护：

```text
clean_audio:
  - /home/qh/WorkPlace/qh/1_DATA/LibriTTS_R/train-clean-100
  - /home/qh/WorkPlace/qh/1_DATA/LibriTTS_R/train-clean-360
  - /home/qh/WorkPlace/qh/1_DATA/LibriTTS_R/train-other-500
  - /home/qh/WorkPlace/qh/1_DATA/hifitts2_48k/wavs
  - /home/qh/WorkPlace/qh/1_DATA/VCTK-48kHz/wavs

noise_audio:
  - /home/qh/WorkPlace/qh/1_DATA/dns5_datasets_fullband/noise_fullband
  - /home/qh/WorkPlace/qh/1_DATA/Data_set_48k/restoration-assets/Demand/48k

rir_audio:
  - /home/qh/WorkPlace/qh/1_DATA/rirs_noises/RIRS_NOISES/real_rirs_isotropic_noises
  - /home/qh/WorkPlace/qh/1_DATA/rirs_noises/RIRS_NOISES/simulated_rirs
  - /home/qh/WorkPlace/qh/1_DATA/Data_set_48k/restoration-assets/gtu-rir
```

本机数据集清单见 `DATASETS.md`。重新扫描：

```bash
python scripts/scan_datasets.py --write DATASETS.md
```

## Prompt 系统

当前 prompt 系统已经接入训练 batch。

`prompt_library.json` 是结构化库：

```text
24 buckets
31680 total prompts
每个 bucket:
  primary       180
  alt           900
  professional 240
```

prompt bucket 由 `degrade_info["applied"]` 决定，例如：

```text
noise
reverb
clip
lowpass
downsample
dynamic_eq
noise+reverb
clip+dynamic_eq
multi
```

style 默认概率：

```text
primary       55%
alt           25%
professional 20%
```

此外还有：

```text
PROMPT_DROPOUT=0.1       # 10% 概率空 prompt，保留无文本增强能力
PROMPT_GENERIC_PROB=0.1  # 10% 概率用泛化恢复指令
PROMPT_SCENE_PROB=0.7    # 70% 概率使用场景标签
```

### 场景标签来源

DEMAND 噪声目录提供弱场景标签，例如：

```text
NRIVER    -> river / running-water / stream
STRAFFIC  -> street-traffic / road / urban traffic
TMETRO    -> metro / subway / train carriage
PCAFETER  -> cafeteria / canteen / crowded cafeteria
DKITCHEN  -> kitchen / dish and appliance / domestic kitchen
```

GTU-RIR 的 `all_records.txt` 提供房间尺寸和 RT60 相关信息。当前不把数值写进 prompt，而是转成粗粒度标签：

```text
small short-reverb room
medium-sized reverberant room
large live-like reverberant room
```

### Prompt 占位符

prompt 库里会有模板：

```text
Remove the {noise_label} background from the utterance and leave the speech natural.
```

训练时会被 `prompt_sampler.py` 填成普通文本：

```text
Remove the river background from the utterance and leave the speech natural.
```

如果没有具体 noise label，会使用默认值：

```text
noise_label = noisy
noise_source = background noise
```

因此不会把 `{noise_label}` 原样喂给模型，也不会因为缺 label 报错。

### 已完成的重要修复

最后检查中发现：旧版 `multi` prompt 会使用固定三元退化模板，可能实际退化是 `noise+reverb+downsample`，prompt 却提到 `lowpass/muffled tone`。

现在已经修复：

```text
multi prompt 使用 {multi_effects}
{multi_effects} 由当前样本真实 applied 退化动态生成
```

例如实际 `applied=['dynamic_eq', 'noise', 'lowpass']` 时，prompt 会变成：

```text
Perform restoration for car noise, slightly dulled tone, and unevenly colored frequency balance in the voice and keep the reconstructed waveform natural.
```

不会再错误描述没有发生的退化。

## 环境准备

创建环境：

```bash
conda create -n train_dream python=3.10
conda activate train_dream
```

安装 PyTorch/torchaudio，按机器 CUDA 版本选择，例如：

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

安装项目依赖：

```bash
cd /root/enhance-dream-multicond
pip install -r requirements.txt
```

初始化 WavTokenizer submodule：

```bash
git submodule update --init --recursive
```

当前默认 checkpoint 路径：

```text
DREAM_PATH=/root/1_CKPT/models/Dream-v0-Base-7B
WAVLM_PATH=/root/1_CKPT/models/wavlm-base-plus
WAVTOKENIZER_CKPT=/root/1_CKPT/audio_codecs/wavtokenizer/WavTokenizer_small_320_24k_4096.ckpt
```

Dream-7B、WavLM、WavTokenizer 权重下载命令和路径修改位置见：

```text
MODEL_DOWNLOADS.md
```

## 训练

### 原生纯音频 DLM（144M scratch）

该路径不加载 Dream-7B，也没有 tokenizer 或文本词表；只保留冻结的 WavLM-large、
Mel/WavLM condition fusion 和 4096 个 WavTokenizer token。实测可训练参数为
145,031,168（相对 plus 的 144,407,808 相差 0.43%）。

```bash
# 先做约 20M native backbone 的单样本正确性闸门（从随机初始化开始）
python scripts/overfit_one_sample.py \
  --config configs/train_native_audio_dlm_overfit.yaml \
  --checkpoint '' --steps 1000 --lr 3e-4 --required-top1 0.95 \
  --output-dir /root/autodl-fs/1_WORK/Dream_GSR/overfit_native_audio

# 5k pilot
CONFIG=configs/train_native_audio_dlm_pilot.yaml bash scripts/train.sh

# pilot 通过后跑完整 150k
CONFIG=configs/train_native_audio_dlm.yaml bash scripts/train.sh
```

native 配置启动时会校验可训练参数预算；validation 分别报告 0.50、0.95、1.00
mask ratio。现有 `scripts/eval_gsr.py` 会根据配置自动加载 plus 或 native checkpoint，
两者使用相同的 32/64-step greedy 评测入口。

默认脚本：

```bash
cd /root/enhance-dream-multicond
PYTHON=/root/miniconda3/envs/train_dream/bin/python \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
bash scripts/train.sh
```

默认训练配置：

```text
DISTRIBUTED=1
NUM_PROCESSES=4
TRAIN_MODE=lora
LORA_R=32
LORA_ALPHA=64
LORA_DROPOUT=0.05
LORA_TARGET_MODULES=all-linear
BATCH_SIZE=1
GRAD_ACCUM_STEPS=16
MAX_STEPS=2000
LR=1e-5
GRADIENT_CHECKPOINTING=1
MASK_PATTERN=mixed
```

### 单进程 debug

```bash
DISTRIBUTED=0 \
PYTHON=/root/miniconda3/envs/train_dream/bin/python \
MAX_STEPS=1 \
BATCH_SIZE=1 \
NUM_WORKERS=0 \
bash scripts/train.sh
```

注意：这个命令会实际加载 Dream/WavTokenizer/WavLM，显存和时间开销比语法检查大很多。

### 4 卡 LoRA

你的 4 张 32GB 卡方案可以使用当前 Accelerate DDP 入口：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NUM_PROCESSES=4 \
TRAIN_MODE=lora \
LORA_R=32 \
LORA_ALPHA=64 \
BATCH_SIZE=1 \
GRAD_ACCUM_STEPS=16 \
GRADIENT_CHECKPOINTING=1 \
bash scripts/train.sh
```

当前实现是 DDP 风格：每张卡各自加载一份 Dream + LoRA + condition encoder。它能扩展 batch/吞吐，但不是 ZeRO/FSDP 参数切分。因此如果后续要做 full fine-tuning 或更长音频，建议再引入 FSDP/DeepSpeed。

### 训练模式

```text
TRAIN_MODE=projector
```

冻结 Dream backbone 和 WavLM，只训练 Mel/WavLM projector、fusion、audio embedding/head。适合先做快速对齐。

```text
TRAIN_MODE=lora
```

默认模式。Dream backbone 通过 PEFT LoRA 训练，同时训练 condition encoder 和 audio output head。

```text
TRAIN_MODE=all
```

全量微调 Dream 除原始 text output head 外的参数。当前 DDP 下显存压力很大，不建议作为第一阶段默认。

## Mask 策略

`diffusion_mask.py` 支持：

```text
random  随机 token mask
span    连续片段 mask
mixed   每条样本随机选择 random 或 span
```

默认：

```text
MASK_PATTERN=mixed
SPAN_MASK_MIN=5
SPAN_MASK_MAX=50
```

设计意图：

- random mask 保证局部修复/denoise 能力。
- span mask 鼓励模型从较少上下文中生成连续 clean audio token。
- mixed 兼顾修复和生成。

## 推理

推理 demo 在：

```text
enhance_dream/infer_demo.py
```

当前推理路径和训练一致：

```text
degraded waveform -> encode_condition()
prompt -> Dream tokenizer
predicted codes -> WavTokenizer decode
```

后续需要补充更完整的 checkpoint 加载和批量评估脚本。

## 已完成改进记录

本工程相对初始版本做了这些关键改动：

1. 新建独立目录 `/root/enhance-dream-multicond`，不直接修改 `/root/enhance-dream` baseline。
2. 输入条件改为 48k degraded audio。
3. Mel acoustic condition 使用 48k log-Mel，75Hz 对齐。
4. WavLM semantic condition 内部重采样到 16k，WavLM frozen，训练 projector。
5. clean target 仍 downsample 到 24k，由 WavTokenizer 提取 discrete code ids。
6. 新增 `FusionConditionEncoder`，支持 `mel/wavlm/mel_wavlm` 和 `gated_mlp/concat_mlp/sum`。
7. Dream 输入 packing 增加 instruction prompt、condition prefix、clean audio target span。
8. 输出侧使用独立 `audio_output_head` 预测 4096 个 WavTokenizer code。
9. 增加 random/span/mixed mask 策略。
10. 训练脚本改为 Accelerate 分布式入口，默认 4 卡 LoRA。
11. 新增大规模 prompt library 和 prompt sampler。
12. 接入 DEMAND 场景标签和 GTU-RIR 粗粒度房间/混响标签。
13. 修复 `multi` prompt 与真实退化不对齐的问题。
14. 补充 `online_degrade_pairs/README.md`，详细说明数据构造与 Prompt 系统。

## 最后检查结果

已完成的轻量检查：

```text
默认数据/checkpoint 路径存在: OK
DataLoader 真实抽样: OK
clean/degraded shape 对齐: OK
clean/degraded 数值 finite: OK
prompt 无占位符残留: OK
prompt_metadata 与 prompt 对齐: OK
multi prompt 动态描述真实 applied 退化: OK
python -m compileall: OK
bash -n scripts/train.sh: OK
train.py --help 参数暴露: OK
accelerate launch --num_processes 4 train.py --help: OK
```

当前环境可见 GPU：

```text
1 x NVIDIA GeForce RTX 5090
```

因此，这次只验证了 4 卡 Accelerate 启动入口和参数解析，没有在当前可见环境里实际跑 4 张卡的训练 step。等机器暴露 4 张 GPU 后，可以直接使用 `CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_PROCESSES=4 bash scripts/train.sh` 做真实训练 smoke。

## 建议训练路线

第一阶段推荐：

```text
1. projector smoke
   - MAX_STEPS=1
   - NUM_WORKERS=0
   - 确认 forward/backward/checkpoint

2. projector overfit
   - 固定少量 VCTK 样本
   - 观察 token CE 是否稳定下降

3. LoRA 4 卡正式训练
   - TRAIN_MODE=lora
   - LORA_R=32
   - BATCH_SIZE=1
   - GRAD_ACCUM_STEPS=16
   - mixed mask + text prompt

4. 固定评估集评估
   - /root/1_DATA/DATA_48k/test/VCTK-GSR-test
```

## 未来计划

短期：

- 跑 1 step 真实训练 smoke，确认 Dream/WavTokenizer/WavLM 共同加载后的显存和 loss。
- 做 8 条 VCTK overfit，验证 token CE 能下降。
- 增加固定评估脚本，覆盖 denoise/dereverb/clip/lowpass/downsample。
- 保存 prompt/degrade_info 抽样日志，便于确认 prompt 分布。

中期：

- 引入 DESED 或其他 sound event 数据，让噪声 prompt 从“场景标签”扩展到“事件标签”。
- 增加更细的 RIR metadata 映射，区分 small room、hall、live-like venue 等。
- 增加专业评估指标：PESQ、STOI、SI-SDR、DNSMOS、speaker similarity。
- 完善推理脚本，支持批量 degraded input + prompt + checkpoint 输出 wav。

长期：

- 接入 SPEAR 或更适合语音语义的 codec/semantic token 表征。
- 加入 target speaker extraction：reference clean speech / speaker embedding / text prompt 联合控制。
- 扩展到多说话人目标提取、多目标人声修复、复杂声场复原。
- 尝试 FSDP/DeepSpeed，支持更大训练范围或 full fine-tuning。
- 探索中文 prompt、多语言 prompt，以及 prompt 与 transcript 的解耦使用方式。
