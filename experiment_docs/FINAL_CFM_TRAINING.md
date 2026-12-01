# 最终使用的 SenSE CFM：训练摘要

## 用的是哪个权重

URGENT nonblind 评测输入为
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`
（1023 条 `fileid_*.flac`）。历史 A800 CFM 评测与后续三种 CFM/Bridge 对照均使用该目录。

## URGENT 三组 CFM 推理对照

推理固定使用 Dream Stage 2 的 `checkpoint_step_00150000.pt`，仅改变 CFM 权重和
`--sense-nfe-step`（1、2、4、8）；Dream 自身的迭代步数保持配置不变。冷启动权重由
20,000 update 的 Trainer checkpoint 导出为同目录下的 `model_20000_infer.safetensors`。

| 模型 | 推理权重 | Bridge 参数 | 输出目录前缀 |
| --- | --- | --- | --- |
| A800 训练 CFM | `SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors` | `standard` | `runs/inference_urgent26_nonblind_a800_cfm_steps{1,2,4,8,32}` |
| 冷启动 CFM | `runs/sense_cfm_coldstart_8npu_b16_20000/model_20000_infer.safetensors` | `standard` | `runs/inference_urgent26_nonblind_coldstart_cfm_steps{1,2,4,8,32}` |
| 冷启动 Bridge | `runs/sense_cfm_bridge_coldstart_8npu_b16_20000/model_20000_infer.safetensors` | `hotstart` | `runs/inference_urgent26_nonblind_coldstart_bridge_steps{1,2,4,8,32}` |
| 热启动 CFM（原始架构） | `runs/sense_cfm_hotstart_4npu_b16_20000/model_20000_infer.safetensors` | `standard` | `runs/inference_urgent26_nonblind_hotstart_cfm_steps{1,2,4,8,32}` |
| Legacy-input 热启动 Bridge | `runs/sense_cfm_legacy_input_hotstart_4npu_b16_20000/model_20000_infer.safetensors` | `legacy_hotstart` | `runs/inference_urgent26_nonblind_legacy_input_hotstart_steps{1,2,4,8,32}` |

2026-09-21 已提交 12 个单机单卡 VC 推理任务（job 名为
`infer-urgent-{a800_cfm,coldstart_cfm,coldstart_bridge}-s{1,2,4,8}`）；每个任务处理
URGENT nonblind 的 1023 条 FLAC。三类模型各取 1 步的单文件 smoke 已验证通过。
新增两类模型的单文件 smoke 也已验证通过；对应的 8 个完整推理任务已于 2026-09-21
提交，job 名为 `infer-urgent-{hotstart_cfm,legacy_input_hotstart}-s{1,2,4,8}`。
五类模型的 32 步补充对照已于同日提交，job 名为
`infer-urgent-{a800_cfm,coldstart_cfm,coldstart_bridge,hotstart_cfm,legacy_input_hotstart}-s32`。

Dream-GSR 的 `cfm_clean24k_ft_winner` 评测使用了 **SenSE CFM Base 的增强微调版**，
选取微调第 **9,000 个更新步**，不是直接使用未微调的 Base 权重。

- 初始化权重：`checkpoints/SenSE/SenSE_Base/SenSE_CFM.safetensors`
- 最终推理权重：`checkpoints/SenSE/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors`
- 历史评测记录使用同一步的 `model_last_9000step.pt`；本机保留了其推理用 safetensors 导出文件。
- 微调程序和运行配置在相邻的 `CGY_WORK/code/gse_baseline/SenSE` 仓库；本仓库只集成冻结的推理解码器。

训练 Dream 的 Stage 1 / Stage 2 **不是**训练这个 CFM 的两个阶段。CFM 从预训练 Base
独立微调；Dream 也独立训练；二者只在推理时串接。

## CFM 怎样训练

对每条干净语音在线施加噪声、混响、带宽限制、编解码、丢包等退化，构成
`clean / degraded` 音频对。冻结的 S3Tokenizer 从 **clean** 音频提取 oracle S3 token；
同时把 clean 和 degraded 音频分别转换为 Mel：

```text
clean 音频    -> S3Tokenizer -> oracle clean S3 token --+
clean 音频    -> clean Mel（训练目标）---------------+--> CFM -> clean Mel
degraded 音频 -> noisy Mel（条件）------------------+
```

CFM 的 DiT 从随机高斯 Mel `x0` 和 clean Mel `x1` 之间随机取时刻 `t`，
输入 `xt = (1-t)x0 + tx1`，用 MSE 学习速度 `x1-x0`。这次是**无 clean 参考条件**
训练：clean Mel 始终作为监督目标，但其作为额外输入的条件通道被完全遮住；
noisy Mel 条件完整保留。CFM/DiT 更新参数，S3Tokenizer 仅生成标签；
BigVGAN 不参与 CFM 的梯度训练，只在推理时把输出 Mel 转成波形。

## 重要训练参数

| 项目 | 实际配置 |
| --- | --- |
| 初始化 | 预训练 SenSE CFM Base；新建优化器，不续训其优化器状态 |
| 输入 / 目标 | clean S3 token + degraded Mel / clean Mel |
| 数据 | 原始采样率至少 24 kHz 的 LibriTTS-R、DNS clean、VCTK、Expresso 等；在线生成退化 |
| 退化采样 | identity 10%、environmental 45%、device 25%、communication 16%、hard compound 4% |
| 时长与采样率 | 24 kHz；最长 10 秒；可变时长 |
| 模型 | DiT，22 层、宽度 1024、16 attention heads；S3 词表 4096、50 Hz |
| 声学表示 | 100 维 Mel，FFT/window 1024、hop 256；BigVGAN 24 kHz 声码器 |
| 微调设置 | AdamW，学习率 1e-5，warmup 1,000 更新步，batch 32/设备，梯度累积 1，梯度裁剪 1.0 |
| 训练计划 / 选用点 | 计划 10 epochs、每 epoch 抽取 100,000 条样本；最终选用第 9,000 更新步 |
| 条件掩码 | clean 参考 Mel 100%，noisy Mel 0%；条件整体丢弃概率 0 |

## 昇腾多卡前处理性能观察

在 Ascend 910B、4 卡、单卡 batch 16、20 update 的相同冷启动配置下，CPU Mel
前端的线程数会直接决定每步速度。测试结果如下（排除了第 1 步的算子预热）：

| 每个 NPU 进程的 CPU 线程数 | 平均 update 耗时 | Mel 耗时（约） |
| ---: | ---: | ---: |
| 1 | 2.51 s | 1.0 s |
| 4 | 1.87 s | 0.4--0.5 s |
| 8 | 1.84 s | 0.35--0.4 s |
| 32 | 2.49 s | 0.9 s |
| 64 | 9.29 s | 8.0 s |

这是旧 CFM 训练快照的设备口径：当时的 Mel/STFT 前端暂时放在 CPU，而 VC 会把
节点级线程数（通常为 64）继承给每一个分布式进程。当前统一后的 Ascend CFM/Native
主路径使用 NPU real-STFT/Mel；CPU 前端只通过显式 parity/debug 配置启用。若复现
这份历史记录，仍需使用它登记的 CPU 配置和 **4 线程/NPU**，不能将旧计时直接视为
当前路径的实现结论。

测试输出保存在 `runs/debug_cfm_threads_20260920/t{1,4,8,32,64}`，对应诊断任务
`job-178987433253072191181-chenguanyu` 和 `job-178987892926022505025-chenguanyu`。

上表依据实际 Hydra 运行快照和 9k 保存日志；运行快照的 `num_workers=2`，
与 SenSE 仓库目前模板中的 `num_workers=8` 不同。原版 Base 权重的预训练过程
并非这次微调，不应将 Base 配置的 20 epochs、7.5e-5 当作本次参数。

## 和 Dream 的关系及注意点

训练 CFM 时喂的是 clean 音频产生的 **oracle S3 token**；最终推理时没有 clean 音频，
将其替换为 **Dream 预测的 S3 token**，并继续使用原始 degraded 音频的 noisy Mel。
因此 CFM 的训练损失不会对 Dream 反向传播，预测 token 错误也可能传递到最终语音。

历史 `cfm_clean24k_ft_winner` 评测使用 Dream Stage 2 的 150k checkpoint、
Dream 32 步采样，以及这个 CFM 的 `CFG strength=0.5`。但该 CFM 微调配置的条件
丢弃概率为 **0**，没有专门训练 CFG 的无条件分支；`0.5` 是历史**推理设置**，
不是 CFM 训练设置，也不保证是理论上匹配的最佳值。

依据：`SenSE/src/sense/train/train_cfm_enhancement.py`、
`SenSE/src/sense/model/enhancement_batch.py`、
`SenSE/src/sense/configs/SenSE_CFM_Enhancement_FT.yaml`、
`SenSE/hydra/SenSE_CFM_Base_clean24k_enhancement_ft/2026-08-18/02-44-18/.hydra/config.yaml`
和 `runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/inference_150kstep/urgent2026_nonblind_test/cfm_clean24k_ft_winner/summary.json`。

## 昇腾上的主要对照实验

为比较初始化方式和条件结构，当前保存了多组 4/8-NPU、单卡 batch 16、目标
20,000 update 的实验。这里的名称以训练行为为准，“冷启动”表示随机初始化，
“热启动 CFM”表示加载 `SenSE_CFM.safetensors`；新 Bridge 的 `hotstart` 是架构开关，
本身仍从随机权重开始。完整配置表见 [`ASCEND_CFM_EXPERIMENTS.md`](ASCEND_CFM_EXPERIMENTS.md)。

| 正式名称 | 配置 | 初始化与结构 | 输出目录 | 当前进度 |
| --- | --- | --- | --- | ---: |
| 冷启动 CFM | `configs/sense_cfm_ascend/coldstart_cfm_20000_8npu.yaml` | 随机初始化；原始 CFM 条件结构 | `runs/sense_cfm_coldstart_8npu_b16_20000` | 20,000/20,000 |
| 冷启动 Bridge | `configs/sense_cfm_ascend/coldstart_bridge_20000_8npu.yaml` | 随机初始化；新的 Bridge 架构，noisy Mel 作为桥的起点 | `runs/sense_cfm_bridge_coldstart_8npu_b16_20000` | 20,000/20,000 |
| Legacy-input 热启动 Bridge | `configs/sense_cfm_ascend/legacy_input_hotstart_20000_b16_4npu.yaml` | 加载预训练 CFM；保持原始 CFM/DiT 投影，noisy Mel 作为输入起点，legacy noisy condition 置零 | `runs/sense_cfm_legacy_input_hotstart_4npu_b16_20000` | 20,000/20,000 |
| 热启动 CFM | `configs/sense_cfm_ascend/hotstart_cfm_20000_b16_4npu.yaml` | 加载预训练 CFM；保留原始 CFM 条件逻辑和模型架构 | `runs/sense_cfm_hotstart_4npu_b16_20000` | 20,000/20,000 |
| 热启动 CFM + CFG 训练 | `configs/sense_cfm_ascend/hotstart_cfm_20000_b16_4npu_cond02.yaml` | 在原始热启动 CFM 上设置 `cond_drop_prob=0.2` | `runs/sense_cfm_hotstart_4npu_b16_cond02_20000` | 运行中 |
| Legacy-input 热启动 Bridge + CFG 训练 | `configs/sense_cfm_ascend/hotstart_bridge_20000_b16_4npu_lr1e4_cond02.yaml` | Legacy-input Bridge，`cond_drop_prob=0.2`，LR `1e-4` | `runs/sense_cfm_legacy_input_hotstart_4npu_b16_lr1e4_cond02_20000` | 20,000/20,000 |

正式实验均使用 24 kHz、10 秒可变长度样本、warmup 1,000 update、梯度累积 1、
`num_workers=2`。4 卡任务采用一个 VC task 分配 4 张 NPU，容器内由
`accelerate launch --num_processes 4` 启动进程；大 checkpoint 先复制到节点本地再由
各 rank 加载。具体实时 update 以 VC 日志中的 `CFM_STEP` 为准。
