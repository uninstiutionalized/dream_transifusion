# MoT noisy-Mel bridge 实验

2026-09-30 新增配置，保留并继续运行 [Gaussian MoT](MOT_TRANSFUSION.md) 实验。此处的 bridge 是配对 noisy→clean **确定性直线 flow matching**，未实现 Schrödinger bridge 或带随机扰动的 SDE。

## 改了什么

令 `y` 为 degraded 音频的 24 kHz、100-band log Mel，`m` 为对齐的 clean Mel：

```text
t ~ Uniform(0,1)
x_t = (1-t) * y + t * m
velocity_target = m - y
h_acoustic = flow_in(x_t) + time_embedding(t)
loss = NTP(S3) + MSE(predicted_velocity, m-y)
```

声学支路通过每层 attention 接收语义 K/V，保留双向声学注意力。语义支路保持因果注意力、clean S3 teacher forcing 和 degraded Whisper 条件。两个 Qwen decoder 全参数训练，Whisper/S3 冻结。

| 项目 | Gaussian 基线 | 本次 bridge |
| --- | --- | --- |
| flow 初态 | 标准高斯噪声 | degraded Mel |
| 训练路径 | Gaussian → clean Mel | degraded Mel → clean Mel |
| 额外 noisy Mel 输入 | 独立投影后加到 hidden | 移除投影，无该通路 |
| 声学网络输入 | 当前状态、时间、noisy Mel；attention 读语义 | 当前状态、时间；attention 读语义 |
| 速度目标 | clean Mel − Gaussian | clean Mel − degraded Mel |
| 随机性 | Gaussian 初态、随机训练 t | 随机训练 t；给定语义时 ODE 确定 |

推理时 `sample_flow(flow_source=noisy_mel, ...)` 以 noisy Mel 的 FP32 副本初始化积分状态，随后每次只根据当前 `x_t`、`t` 和语义条件求速度。原 noisy Mel 不再作为额外条件反复传入网络。求解器为 midpoint，每步两次网络求值。训练的 clean Mel 只用于插值和监督，采样不接受 clean Mel。

通过配置 `flow_mode: noisy_bridge` 启用；省略该字段默认是原来的 `gaussian`。训练恢复会校验 flow_mode，避免误把旧 Gaussian checkpoint 续训成 bridge。bridge 比 Gaussian 少 `100×1024=102,400` 个输入投影参数，可训练参数 **893,992,480**，含冻结 Whisper 共 **1,529,041,440**；其余公共模块初始化保持相同 RNG 次序。

## 公平比较和运行

- 相同 clean/noise/RIR manifest、语言采样 6:1:2、24 kHz 波形、16 kHz Whisper/S3、最长 10 秒。
- 相同 Stage 1 balanced 和 Stage 2 hard 退化；LR 分别 5e-5 和 1e-5，Stage 1 warmup 1000，cosine 调度；AdamW、损失权重、梯度裁剪沿用原配置。
- 两组当前均为 **2 卡 × batch 8 × 累积 1 = global batch 16**；Gaussian 在 2026-10-01 从 12,000 步恢复前使用单卡 batch 4、累积 4。
- 两阶段 **50,000 + 100,000 = 150,000 optimizer steps**，共 **2,400,000 个样本呈现次数**，不是不重复语料条数。卡数改变后不保证样本顺序、padding、token/frame 归一化权重及数值轨迹完全相同；也不是等 FLOPs 对照。
- bridge 使用 GPU **2、3**（A800 80GB），Gaussian 使用 GPU **0、1**。bridge 最初从两套 Qwen 预训练权重初始化，不恢复 Gaussian checkpoint；2026-10-01 从自身 5,000 步 checkpoint 续训。

配置：[Stage 1](../configs/mot/train_qwen3_mot_gse_bridge_24k_stage1.yaml)、[Stage 2](../configs/mot/train_qwen3_mot_gse_bridge_24k_stage2.yaml)。用户 conda 解释器沿用 `dream-gsr-train`。

首次启动完整两阶段流程（仅用于全新实验；当前已有 run，请勿并发重复执行）：

```bash
CUDA_VISIBLE_DEVICES=2,3 bash scripts/train_mot_gse_bridge_stages.sh
```

该脚本在 Stage 1 成功完成后自动从其 `latest.pt` 恢复，运行 Stage 2 到绝对 step 150,000。若训练报错则停止，不自动覆盖或重启已有 run。2026-10-01 的续训使用下面的单阶段入口，目前只运行到 50,000 步，需要另行接续 Stage 2。

手动启动/恢复单独阶段：

```bash
CUDA_VISIBLE_DEVICES=2,3 bash scripts/train_mot_gse_bridge.sh \
  --resume runs/train_s3_mot_qwen3_06b_bridge_24k_stage1/latest.pt

CUDA_VISIBLE_DEVICES=2,3 bash scripts/train_mot_gse_bridge.sh \
  --config configs/mot/train_qwen3_mot_gse_bridge_24k_stage2.yaml \
  --resume runs/train_s3_mot_qwen3_06b_bridge_24k_stage1/latest.pt
```

`expected_global_batch=16` 会拒绝误用单卡等不匹配的启动方式。默认每 10000 步保存 checkpoint，每 10 步记录训练指标；flow probe 仍每 1000 步执行。

## W&B 和效果诊断

启用 `report_to: wandb`，project=`dream-gsr`。启动环境没有 `WANDB_API_KEY` 或 api.wandb.ai 的 netrc 凭据，当前使用 **offline** 模式。W&B 文件在各 run 的 `wandb/` 下；本地另存 `train_metrics.jsonl` 和 `flow_probe_metrics.jsonl`。以后登录 W&B 后可以同步具体 offline run 目录。

记录完整配置、flow_mode、数据清单、学习率、卡数、batch/累积、参数量与样本预算。训练指标包括：

- 总 loss、NTP loss、flow loss、S3 accuracy/top5、预测熵。
- 语义/声学学习率、裁剪前总梯度范数、optimizer steps/s、全局 samples/s、samples_seen、rank 0 峰值显存。
- flow 时间均值、预测速度 RMS、noisy-clean Mel MSE、相对于零速度预测的 MSE 比值。
- 从训练插值点作局部端点估计的 MSE，记录为 `train/flow/interpolation_endpoint_mse`，不能把它当成实际推理结果。
- 按退化类型的 token CE、退化比例和有效音频长度。

多卡标量指标汇总两个 rank；有条件才出现的退化指标按实际出现次数聚合。每卡 loss 本身按其有效 token/frame 平均，再由 DDP 平均梯度，沿用现有训练目标。

第 1 步及每 1000 步，对固定的首个训练样本做 **8 步真实 ODE 积分**，记录 `train_probe_oracle_s3/*`：noisy Mel MSE、生成 Mel MSE/MAE、MSE 改善 dB，以及 noisy/generated/clean Mel 图（共用 log-Mel 显示范围 [-12,4]）。输入保存为 `flow_probe_input.pt`，每次结果保存在 `flow_probes/`；Stage 2 沿用同一个 probe 输入。

**这个 probe 使用真实 S3 标签，而且来自训练集；仅诊断声学桥的积分行为。** 它不是完整自回归 S3 生成后的泛化效果，也不提供 DNSMOS/CAcc 等结论。两个 flow 的速度目标和尺度不同，不能仅以谁的 flow loss 更低判断优劣。最终需在相同步数 checkpoint 上、同一组测试音频和语义条件下评测。

## 验证记录

相关测试 **20 passed**，覆盖 Gaussian 回归、bridge 路径端点/速度目标、移除条件投影、所有训练参数梯度、identity 零速度目标、midpoint 初态/更新且不重复注入源 Mel、波形输入与 S3 路径、两卡有效 batch 和两阶段预算。

双卡 launchcheck 完成约 100 步，梯度和实际 ODE 采样均正常。检查发现 W&B 0.30 对浮点灰度图直接转整数导致图像近全黑，已显式转成 0–255 的 uint8 图片。该短验证记录保存在 `runs/train_s3_mot_qwen3_06b_bridge_24k_stage1_launchcheck/`，不作为正式预算内 checkpoint 或比较结果；正式实验在修正记录格式后从 step 0 重新启动。

正式运行目录：[bridge Stage 1](../runs/train_s3_mot_qwen3_06b_bridge_24k_stage1/)。历史首次启动的 `launch.json` 记录启动条件，`pipeline.pid` 是当时两阶段父进程 PID（232974），该流程已结束。当前续训见 [2026-10-01 启动记录](../outputs/mot_resume_20261001_131941/launches.json)，进度查看 `train_resume_20261001_131941.log` 和 W&B/JSONL；初期 loss 与单个样本 probe 不代表收敛或最终音质。

正式 run 已确认推进到 step 20：NTP=10.5206、flow=6.2537，梯度有限；W&B 离线 run ID=`muawv23n`，三张 Mel 图的像素范围已核验正常。第 1 步 probe：noisy MSE=2.53985，生成 MSE=5.82059，改善=-3.60 dB，因此当前尚无优于输入的效果证据。Gaussian 基线同一时刻仍在训练（约 step 10250）。
