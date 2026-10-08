# URGENT non-blind CFM/Bridge 输出汇总

## 结论先看

本次对照在同一套 Dream 输出上只替换 SenSE CFM/Bridge 权重，并将 CFM 采样步数设为
`1/2/4/8/32`。结果非常清楚：

```text
热启动 CFM ~= A800 历史 CFM
    > legacy-input 热启动 Bridge
    > 冷启动 Bridge
    > 冷启动 CFM
```

- **热启动 CFM 基本复现了 A800 基线**，8 步时 OVRL 为 `3.159`，A800 为 `3.161`；
  NISQA/UTMOS 也在误差范围内。
- **1 步 CFM 不够**。A800/热启动 CFM 从 1 步到 2 步提升最大，4--8 步基本稳定；
  32 步没有继续提升。
- **冷启动 CFM 没有在 20k updates 内学到可用的增强映射**，所有采样步数都明显低于
  其他模型。
- **冷启动 Bridge 比冷启动 CFM 好**，但增加 NFE 步数几乎没有收益，说明主要瓶颈是
  模型训练状态而不是 ODE 离散误差。
- **legacy-input 热启动 Bridge 明显有效，但仍低于原始 CFM**。它在 2 步达到本组最好
  结果，继续增加步数反而下降，暂时不应默认用 8 或 32 步。

## 评测范围和可复现信息

| 项目 | 设置 |
| --- | --- |
| 数据集 | URGENT 2026 Track-1 non-blind |
| 输入目录 | `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy` |
| 音频数 | 1023 条 `fileid_*.flac`；每个输出目录均有 1023 条 `fileid_*.wav` |
| Dream checkpoint | `runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt` |
| Dream masked decoding | 固定 32 步（见各目录 `manifest.jsonl` 的 `steps: 32`） |
| CFM NFE 对照 | 目录后缀 `steps1/2/4/8/32`，分别代表 CFM ODE 采样步数 |
| 评测时间 | 主要在 2026-09-21 完成，32 步补充结果在 2026-09-22 00:25 左右完成 |
| 当前已测指标 | DNSMOS（SIG/BAK/OVRL/P808）、NISQA MOS、UTMOS |

当前 Ascend 评测链路没有计算 CAcc、RawNet3/WavLM SpkSim，因此不能把下面的表格
直接当成论文的完整系统指标。

## 模型和权重

| 标记 | 模型含义 | 训练/初始化 | 权重或配置 |
| --- | --- | --- | --- |
| `a800_cfm` | 历史 A800 enhancement FT CFM | SenSE Base 上微调到 9000 update；作为质量基线 | `checkpoints/SenSE/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors` |
| `hotstart_cfm` | Ascend 热启动 CFM | 原始 CFM 架构，加载外部 SenSE Base 后训练 20k；不是从随机权重开始 | `configs/sense_cfm_ascend/hotstart_cfm_20000_b16_4npu.yaml`；`runs/sense_cfm_hotstart_4npu_b16_20000/model_20000_infer.safetensors` |
| `coldstart_cfm` | Ascend 冷启动 CFM | 原始 CFM 架构，随机初始化，20k updates | `configs/sense_cfm_ascend/coldstart_cfm_20000_8npu.yaml`；`runs/sense_cfm_coldstart_8npu_b16_20000/model_20000_infer.safetensors` |
| `coldstart_bridge` | Ascend 冷启动 Bridge | 新 Bridge 架构；noisy Mel 是 flow 起点，直接流向 clean Mel；随机初始化，20k updates | `configs/sense_cfm_ascend/coldstart_bridge_20000_8npu.yaml`；`runs/sense_cfm_bridge_coldstart_8npu_b16_20000/model_20000_infer.safetensors` |
| `legacy_input_hotstart` | legacy-input 热启动 Bridge | 加载 SenSE Base，保留原始 CFM 输入投影；noisy Mel 做 flow 起点，旧 noisy-condition 通道置零；20k updates | `configs/sense_cfm_ascend/legacy_input_hotstart_20000_b16_4npu.yaml`；`runs/sense_cfm_legacy_input_hotstart_4npu_b16_20000/model_20000_infer.safetensors` |

这里的 `a800_cfm` 表示**权重来源**，本次 1/2/4/8/32 步推理和其余模型一样是在
Ascend 评测链路上执行的；不要把它理解成这次又占用了 A800。

## 质量指标

数值均为 1023 条音频的汇总均值。DNSMOS 的 SIG/BAK/OVRL 越高越好；NISQA MOS 和
UTMOS 越高越好。

每个指标单独成表：行是模型，列是 CFM NFE 步数。每列最高值用粗体标出，表示该
采样步数下的 SOTA；并列时同时标出。

### DNSMOS SIG

| 模型 | 1 步 | 2 步 | 4 步 | 8 步 | 32 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A800 CFM | 3.009 | 3.380 | 3.425 | **3.421** | 3.403 |
| 热启动 CFM | 3.013 | **3.381** | **3.427** | 3.420 | **3.404** |
| 冷启动 CFM | 1.441 | 2.027 | 2.193 | 2.054 | 1.895 |
| 冷启动 Bridge | 2.154 | 2.168 | 2.201 | 2.220 | 2.230 |
| legacy-input 热启动 Bridge | **3.260** | 3.311 | 3.286 | 3.250 | 3.230 |

### DNSMOS BAK

| 模型 | 1 步 | 2 步 | 4 步 | 8 步 | 32 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A800 CFM | 3.926 | **4.075** | **4.064** | **4.054** | **4.026** |
| 热启动 CFM | 3.928 | 4.070 | 4.063 | 4.050 | 4.021 |
| 冷启动 CFM | 3.064 | 3.190 | 3.131 | 3.014 | 2.899 |
| 冷启动 Bridge | 3.194 | 3.233 | 3.200 | 3.184 | 3.175 |
| legacy-input 热启动 Bridge | **4.024** | 4.036 | 4.004 | 3.964 | 3.929 |

### DNSMOS OVRL

| 模型 | 1 步 | 2 步 | 4 步 | 8 步 | 32 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A800 CFM | 2.746 | **3.132** | 3.169 | **3.161** | **3.130** |
| 热启动 CFM | 2.748 | 3.130 | **3.171** | 3.159 | **3.130** |
| 冷启动 CFM | 1.379 | 1.775 | 1.870 | 1.750 | 1.633 |
| 冷启动 Bridge | 1.883 | 1.898 | 1.912 | 1.920 | 1.924 |
| legacy-input 热启动 Bridge | **3.005** | 3.055 | 3.018 | 2.970 | 2.937 |

### NISQA MOS

| 模型 | 1 步 | 2 步 | 4 步 | 8 步 | 32 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A800 CFM | 2.777 | 3.513 | 3.716 | 3.841 | 3.782 |
| 热启动 CFM | 2.893 | **3.616** | **3.765** | **3.873** | **3.801** |
| 冷启动 CFM | 1.412 | 1.731 | 1.720 | 1.606 | 1.493 |
| 冷启动 Bridge | 1.520 | 1.534 | 1.519 | 1.506 | 1.496 |
| legacy-input 热启动 Bridge | **3.025** | 3.244 | 3.184 | 3.100 | 2.996 |

### UTMOS

| 模型 | 1 步 | 2 步 | 4 步 | 8 步 | 32 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A800 CFM | 1.665 | 2.432 | 2.724 | 2.795 | 2.732 |
| 热启动 CFM | 1.701 | 2.481 | **2.756** | **2.800** | **2.738** |
| 冷启动 CFM | 1.257 | 1.284 | 1.308 | 1.282 | 1.268 |
| 冷启动 Bridge | 1.421 | 1.440 | 1.446 | 1.448 | 1.448 |
| legacy-input 热启动 Bridge | **2.412** | **2.580** | 2.548 | 2.477 | 2.402 |

P808 结果保存在每个目录的 `eval_ascend/_dnsmos.json`。五类模型对应的原始输出目录分别为：

```text
runs/inference_urgent26_nonblind_{a800_cfm,coldstart_cfm,coldstart_bridge,
  hotstart_cfm,legacy_input_hotstart}_steps{1,2,4,8,32}/
```

每个目录内的评测文件为：

```text
eval_ascend/_dnsmos.json
eval_ascend/_nisqa.json
eval_ascend/_utmos.json
```

### DNSMOS P808

| 模型 | 1 步 | 2 步 | 4 步 | 8 步 | 32 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A800 CFM | 3.380 | 3.616 | 3.690 | **3.696** | 3.676 |
| 热启动 CFM | 3.393 | **3.639** | **3.698** | **3.696** | **3.679** |
| 冷启动 CFM | 2.364 | 2.650 | 2.752 | 2.671 | 2.563 |
| 冷启动 Bridge | 2.709 | 2.743 | 2.762 | 2.772 | 2.776 |
| legacy-input 热启动 Bridge | **3.534** | 3.593 | 3.571 | 3.536 | 3.507 |

## 按用途的建议

| 用途 | 建议配置 | 原因 |
| --- | --- | --- |
| 复现历史质量基线 | `hotstart_cfm`，4--8 CFM NFE | 与 A800 结果几乎一致；8 步 NISQA/UTMOS 最好，4 步 OVRL 略高 |
| 低延迟 CFM | `hotstart_cfm`，4 步 | 相比 8 步减少一半 CFM 评估，质量已基本稳定 |
| 继续研究 Bridge | `legacy_input_hotstart`，先用 2 步 | 当前 Bridge 结果在 2 步最好；需要等待新训练实验判断是否能改善 |
| 判断随机初始化是否足够 | 不建议使用冷启动 CFM/Bridge 作为系统模型 | 20k updates 的质量仍明显落后，不能只靠增加推理步数补救 |

## 与论文完整指标的区别

论文对齐的历史目录不是上面的 `*_steps*` Ascend 对照目录，而是：

```text
runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/
  inference_150kstep/urgent2026_nonblind_test/
    cfm_clean24k_ft_legacy_s2_cfg_token_only/
```

该历史结果的 URGENT 指标为：

```text
DNSMOS SIG/BAK/OVRL = 3.477 / 4.093 / 3.225
NISQA MOS            = 4.042
CAcc                 = 80.61
SpkSim               = 0.640
```

它使用 Dream 两步 masked decode、SenSE enhancement FT 的 9000-step CFM、CFM 8-step
采样和 token-only CFG。当前这批 Ascend `*_steps*` 结果固定 Dream 32 步，且只测了
DNSMOS/NISQA/UTMOS，所以两者不能逐项当作同一实验复现；它们适合用来比较 CFM 初始
权重、Bridge 结构和 NFE 步数的相对变化。
