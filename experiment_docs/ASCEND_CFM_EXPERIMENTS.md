# Ascend CFM/Bridge 实验清单

更新时间：2026-09-22

本文记录当前仓库中 Ascend CFM/Bridge 训练的配置、状态和 checkpoint 保留策略。所有正式任务都使用单机多卡：VC 分配一个 task 和多张 NPU，容器内由 `accelerate launch` 启动本地进程；本节点没有可用的跨机 HCCL 通信。

## 通用配置

| 项目 | 配置 |
| --- | --- |
| 镜像 | `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6` |
| 分区 | `pdgpu-sjtu-ai` |
| 数据 | `configs/sense_cfm_ascend/data_clean24k.yaml`；24 kHz、最长 10 s、可变长度、在线退化 |
| 退化 | `configs/sense_cfm_ascend/v2_unified.yaml`；DNS/DEMAND 噪声、RIR 和设备/编解码退化 |
| Mel | 100-band BigVGAN Mel，`hop_length=256`、`n_fft=1024` |
| 前端线程 | `CFM_CPU_THREADS=4`，每个 NPU rank 4 个 CPU 线程 |
| TensorBoard | 默认位于每个输出目录的 `tensorboard/` |
| checkpoint 清理 | 保留 `model_last.pt`、最终步 `model_<N>.pt` 和 `model_<N>_infer.safetensors`；已结束任务删除中间 `model_10000.pt`。正在运行的目录不清理。 |

## 正式训练

| 实验 | 配置 | 初始化/架构 | 条件丢弃 | NPU × 单卡 batch（global） | LR / steps | 状态与最终权重 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 冷启动 CFM | [`coldstart_cfm_20000_8npu.yaml`](../configs/sense_cfm_ascend/coldstart_cfm_20000_8npu.yaml) | 随机初始化，原始 CFM | 0 | 8 × 16（128） | `1e-5` / 20k | 已完成；`runs/sense_cfm_coldstart_8npu_b16_20000/model_20000_infer.safetensors` |
| 冷启动 CFM，LR 敏感性 | [`coldstart_cfm_20000_b16_4npu_lr1e4.yaml`](../configs/sense_cfm_ascend/coldstart_cfm_20000_b16_4npu_lr1e4.yaml) | 随机初始化，原始 CFM | 0 | 4 × 16（64） | `1e-4` / 20k | 已完成；`runs/sense_cfm_coldstart_4npu_b16_lr1e4_20000/model_20000.pt`、`model_last.pt` |
| 冷启动 Bridge | [`coldstart_bridge_20000_8npu.yaml`](../configs/sense_cfm_ascend/coldstart_bridge_20000_8npu.yaml) | 随机初始化；noisy Mel 为 flow 起点，删除第二个 noisy-condition 分支 | 0 | 8 × 16（128） | `1e-5` / 20k | 已完成；`runs/sense_cfm_bridge_coldstart_8npu_b16_20000/model_20000_infer.safetensors` |
| 冷启动 Bridge，LR 敏感性 | [`coldstart_bridge_20000_b16_4npu_lr1e4.yaml`](../configs/sense_cfm_ascend/coldstart_bridge_20000_b16_4npu_lr1e4.yaml) | 同上，新 Bridge 架构 | 0 | 4 × 16（64） | `1e-4` / 20k | 已完成；`runs/sense_cfm_bridge_coldstart_4npu_b16_lr1e4_20000/model_20000.pt`、`model_last.pt` |
| 热启动 CFM | [`hotstart_cfm_20000_b16_4npu.yaml`](../configs/sense_cfm_ascend/hotstart_cfm_20000_b16_4npu.yaml) | 加载外部 SenSE Base，原始 CFM 架构 | 0 | 4 × 16（64） | `1e-5` / 20k | 已完成；`runs/sense_cfm_hotstart_4npu_b16_20000/model_20000_infer.safetensors` |
| 热启动 CFM + CFG 训练 | [`hotstart_cfm_20000_b16_4npu_cond02.yaml`](../configs/sense_cfm_ascend/hotstart_cfm_20000_b16_4npu_cond02.yaml) | 加载外部 SenSE Base，原始 CFM 架构 | **0.2** | 4 × 16（64） | `1e-5` / 20k | **运行中**；VC job `job-179005800438064342534-chenguanyu`；输出 `runs/sense_cfm_hotstart_4npu_b16_cond02_20000/` |
| Legacy-input 热启动 Bridge | [`legacy_input_hotstart_20000_b16_4npu.yaml`](../configs/sense_cfm_ascend/legacy_input_hotstart_20000_b16_4npu.yaml) | 加载 Base；noisy Mel 为起点，旧 noisy-condition 通道置零 | 0 | 4 × 16（64） | `1e-5` / 20k | 已完成；`runs/sense_cfm_legacy_input_hotstart_4npu_b16_20000/model_20000_infer.safetensors` |
| Legacy-input 热启动 Bridge，LR 敏感性 | [`hotstart_bridge_20000_b16_4npu_lr1e4.yaml`](../configs/sense_cfm_ascend/hotstart_bridge_20000_b16_4npu_lr1e4.yaml) | 加载 Base；legacy noisy-condition 置零 | 0 | 4 × 16（64） | `1e-4` / 20k | 已完成；`runs/sense_cfm_bridge_hotstart_4npu_b16_lr1e4_20000/model_20000.pt`、`model_last.pt` |
| Legacy-input 热启动 Bridge + CFG 训练 | [`hotstart_bridge_20000_b16_4npu_lr1e4_cond02.yaml`](../configs/sense_cfm_ascend/hotstart_bridge_20000_b16_4npu_lr1e4_cond02.yaml) | 加载 Base；legacy noisy-condition 置零 | **0.2** | 4 × 16（64） | `1e-4` / 20k | 已完成；VC job `job-179001502498352568538-chenguanyu`；`runs/sense_cfm_legacy_input_hotstart_4npu_b16_lr1e4_cond02_20000/model_20000.pt`、`model_last.pt` |
| Legacy-input 热启动 Bridge + CFG 训练，低 LR 对照 | [`hotstart_bridge_20000_b16_4npu_lr1e5_cond02.yaml`](../configs/sense_cfm_ascend/hotstart_bridge_20000_b16_4npu_lr1e5_cond02.yaml) | 加载 Base；legacy noisy-condition 置零；相对上一行仅改 LR 和独立输出目录 | **0.2** | 4 × 16（64） | `1e-5` / 20k；warmup 1000 | 已提交、排队中；VC job `job-179006277602743052073-chenguanyu`；输出 `runs/sense_cfm_legacy_input_hotstart_4npu_b16_lr1e5_cond02_20000/` |
| 新 Bridge 长跑 | [`coldstart_bridge_20000_b16_4npu_lr1e4.yaml`](../configs/sense_cfm_ascend/coldstart_bridge_20000_b16_4npu_lr1e4.yaml) + `--max-updates 100000` | 随机初始化，新 Bridge 架构；使用 indexed data 配置 | 0 | 4 × 16（64） | `1e-4` / **100k** | **运行中**；VC job `job-179001502501085150175-chenguanyu`；输出 `runs/sense_cfm_bridge_coldstart_4npu_b16_lr1e4_100000/` |

## 复现、smoke 和调试

### 低 LR 热启动 Bridge 对照的提交记录

`job-179006277602743052073-chenguanyu`：训练镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`，分区 `pdgpu-sjtu-ai`，固定节点 `szaic-mlops-npu-0004`，单 VC task、4 NPU、16 CPU、384G RAM；挂载 home 同绝对路径。容器内 `accelerate launch --multi_gpu --num_machines 1 --num_processes 4 --num_cpu_threads_per_process 4 --main_process_port 29533 scripts/train_sense_cfm_ascend.py --config configs/sense_cfm_ascend/hotstart_bridge_20000_b16_4npu_lr1e5_cond02.yaml --data-config runs/sense_cfm_data_index/data_clean24k_indexed.yaml`，`CFM_CPU_THREADS=4`。`cfg_strength` 只在推理时确定，此训练任务不适用。

### LR=1e-4 实验的系统评测

四个已完成的 20k、`LR=1e-4` 实验使用 Dream Stage 2 checkpoint `runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`，URGENT 2026 track1 nonblind 输入目录，推理显式固定 `cfg_strength=0.5`、`cfg_null_mode=token_and_noisy`、seed 0，步数为 1/2/4/8/32。推理镜像为 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`，单 task、单 NPU、8 CPU、96G；输出目录统一为 `runs/inference_urgent26_nonblind_<label>_steps<N>/`。

| 模型 label | CFM checkpoint | variant | 推理任务状态 |
| --- | --- | --- | --- |
| `lr1e4_coldstart_cfm` | `runs/sense_cfm_coldstart_4npu_b16_lr1e4_20000/model_20000_infer.safetensors` | `standard` | 1/2/4/8/32 已提交；部分运行中，其余 `Waiting/WaitQuotaGPU` |
| `lr1e4_coldstart_bridge` | `runs/sense_cfm_bridge_coldstart_4npu_b16_lr1e4_20000/model_20000_infer.safetensors` | `hotstart` | 1/2/4/8/32 已提交；部分运行中，其余 `Waiting/WaitQuotaGPU` |
| `lr1e4_hotstart_bridge` | `runs/sense_cfm_bridge_hotstart_4npu_b16_lr1e4_20000/model_20000_infer.safetensors` | `legacy_hotstart` | 1/2/4/8/32 已提交；部分运行中，其余 `Waiting/WaitQuotaGPU` |
| `lr1e4_hotstart_bridge_cond02` | `runs/sense_cfm_legacy_input_hotstart_4npu_b16_lr1e4_cond02_20000/model_20000_infer.safetensors` | `legacy_hotstart` | 1/2/4/8/32 已提交；部分运行中，其余 `Waiting/WaitQuotaGPU` |

VC job ID（按模型、步数 1/2/4/8/32 顺序）如下：

- `lr1e4_coldstart_cfm`: `job-179007949381386716285-chenguanyu`, `job-179007949403852688312-chenguanyu`, `job-179007949381388383383-chenguanyu`, `job-179007949403723482880-chenguanyu`, `job-179007949386970498143-chenguanyu`
- `lr1e4_coldstart_bridge`: `job-179007949388539385255-chenguanyu`, `job-179007949388089399236-chenguanyu`, `job-179007949417738163991-chenguanyu`, `job-179007949418415076116-chenguanyu`, `job-179007949398101526942-chenguanyu`
- `lr1e4_hotstart_bridge`: `job-179007949403805441085-chenguanyu`, `job-179007949418090479458-chenguanyu`, `job-179007949399609760421-chenguanyu`, `job-179007949396485049516-chenguanyu`, `job-179007949387783911067-chenguanyu`
- `lr1e4_hotstart_bridge_cond02`: `job-179007949396651331010-chenguanyu`, `job-179007949386152399266-chenguanyu`, `job-179007949402926731498-chenguanyu`, `job-179007949426611184187-chenguanyu`, `job-179007949418483041938-chenguanyu`

每个输出目录生成完整 1023 条音频后，再用 `eval-ascend-cann8.2-v2` 的 `scripts/eval_quality_ascend.py` 写入 `eval_ascend/`，不覆盖既有基线目录。

这些目录用于验证启动、数据路径、TensorBoard、线程和设备放置，不作为质量基线：

| 用途 | 配置/目录 | 说明 |
| --- | --- | --- |
| 9000-step Bridge 验证 | [`bridge_9000_8npu.yaml`](../configs/sense_cfm_ascend/bridge_9000_8npu.yaml) | 新 Bridge 的启动和 loss 验证 |
| 2-update smoke | [`hotstart_smoke.yaml`](../configs/sense_cfm_ascend/hotstart_smoke.yaml) | 验证前向、反向、保存和 TensorBoard |
| 预训练 CFM 复现 | [`repro_9000.yaml`](../configs/sense_cfm_ascend/repro_9000.yaml)、[`repro_4500_b16.yaml`](../configs/sense_cfm_ascend/repro_4500_b16.yaml) | Base 初始化的吞吐/步数复现 |
| Legacy Bridge 9000-step | [`legacy_input_hotstart_9000.yaml`](../configs/sense_cfm_ascend/legacy_input_hotstart_9000.yaml) | 旧输入投影兼容性验证 |
| DDP、S3、线程和 TensorBoard 调试 | `runs/cfm_*`、`runs/sense_cfm_*_smoke*`、`runs/*_tb` | 保留配置和 runtime；不用于系统级评测 |

调试目录中的大体积 `model_last.pt` 已清理，只保留配置、runtime 和可读日志；正式复现目录和正式训练目录的最终 checkpoint 未删除。

## 解释名称时的约定

- “热启动 CFM”指加载 `SenSE_CFM.safetensors`。
- 新 Bridge 的 `hotstart: true` 是架构开关，训练仍从随机权重开始；它不能和“加载 Base 的热启动”混用。
- `legacy_input_hotstart` 才是“加载 Base + 保持原始输入投影 + 将旧 noisy condition 置零”的兼容分支。
- `cond_drop_prob=0.2` 的训练会随机生成 null-condition 样本，和只在推理时打开 CFG 的 `cond_drop_prob=0` 实验应分开记录。
