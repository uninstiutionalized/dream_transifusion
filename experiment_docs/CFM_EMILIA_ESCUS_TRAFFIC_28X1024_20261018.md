# Emilia + DNS/DEMAND/ESC-US/Sound-of-Traffic CFM

本实验登记新的冷启动 CFM。训练入口使用现有 `enhance_cfm.train` 双 stage
链路，8 卡单机运行，动态帧组批和在线退化逻辑保持当前 CFM 复现一致。

配置：

`configs/sense_cfm_ascend/emilia_escus_traffic_dns_two_stage_28x1024_8npu.yaml`

## 数据

- clean：`configs/data/emilia_ovrl340_noise_full.yaml` 中的 14 个 Emilia
  packed source，来自 `sense_emilia_selected_20261005`，沿用已有 DNSMOS
  calibrated `OVRL > 3.40` 清单和
  `runs/transfusion_clean_durations_emilia_full_20261018/index.json`。
  source weight 使用该 index 的保留时长（小时），不再使用文件数或
  English:Chinese:other `7:2:1` 比例。
- noise：`dataset/noise_full_20261015/noise_all_no_esc50.json`，共约
  701.620 h / 280,101 条：DNS non-vocal 150.833 h、DEMAND 8.000 h、按
  明确人声元数据过滤后的 ESC-US 292.571 h、Sound of Traffic loc1--loc6
  250.217 h。ESC-50 不加入本实验；Sound of Traffic 保留交通现场录音，
  不另做 speech 内容筛选。
- RIR：沿用 DNS RIR 清单。
- 退化：Stage 1 `v2_stage1_balanced.yaml`，Stage 2
  `v2_stage2_hard.yaml`。

## 模型和训练量

- CFM DiT：`dim=1024`、`depth=28`、`heads=16`；保留 CFM 原生
  `dim_head=64`、`ff_mult=2`、4 个卷积条件层。这样只把层数扩展到与新
  Transfusion acoustic branch 对齐，避免同时改变 CFM 的注意力/FFN 宽度。
- 每卡上限 76,800 Mel frames，最多 128 条、最长 10 s；抽样后按时长动态分桶，
  再随机打乱 batch。
- Stage 1：累计 20,000 updates，LR `7.5e-5`，warmup `5,000`。
- Stage 2：累计 60,000 updates（新增 40,000），LR `1.5e-5`，无 warmup。
- 每 10,000 updates 保存 checkpoint；W&B 使用 offline 模式。
- 训练时 `cond_drop_prob=0.2`；`cfg_strength=0.5` 仅适用于推理。

旧 30 秒配方的有效帧量估计不再用于本实验；10 秒上限和新的保留时长权重
会改变实际分布，最终以 `metrics.jsonl` 的 `audio_frames` 为准。

## 提交状态

本配置用于正式 8 卡 CFM 任务。提交时使用单个 VC task（8 张 NPU），容器内
由 `enhance_cfm/launch.sh` 调用 `accelerate launch --num_processes 8`；启动后
必须显式选择 `--step-plan 20k_40k` 或 `--step-plan 30k_60k`，并核对
`CFM_DATA_READY`、`CFM_TRAINING_SETUP` 和首个 `CFM_STEP` 日志。两套方案的
分阶段帧数登记见 [`TRAINING_STEP_PLANS_20261019.md`](TRAINING_STEP_PLANS_20261019.md)。

## 待启动的两个 Transfusion DLM 对照

以下两个实验共享上面的 Emilia clean、合并噪声和双 stage 退化/采样策略，
均预加载 TIMUSE Stage 2 的 Dream-7B LoRA，并保持 LoRA 参数可训练；暂不
在本页启动，待后续由 guxiaoyu 提交：

1. `dream7b_dlm_latent_timuse_lora_stage1.yaml` / `stage2.yaml`：FM 使用 DLM masked/
   denoised latent K/V。
2. `dream7b_predicted_token_kv_timuse_lora_stage1.yaml` / `stage2.yaml`：FM 使用 DLM
   预测 token 重新编码的 K/V。

两者的详细语义条件对齐记录见
`experiment_docs/TRANSFUSION_DLM_FM_CONDITIONING_20261018.md`。
