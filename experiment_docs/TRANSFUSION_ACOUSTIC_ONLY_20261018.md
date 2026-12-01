# Dream-7B Transfusion：语义冻结、声学支路单独训练

> 2026-11-30归档说明：Dream Transfusion专属配置已按用户要求删除，本文保留历史实验参数和结果，旧启动命令不再作为当前入口。见[本次清理记录](inventory_20261130/CLEANUP.md)。

2026-11-06：此系列明确作为**声学训练初始化起点**，不作为具有语义/声学联合反传的
Transfusion。最终 10 秒管线 90k checkpoint 的后续实验见
[20k + 40k 联合训练](TRANSFUSION_JOINT_FROM90K_20K40K_20261106.md)。

## 目的

在与当前 TIMUSE 初始化 DLM-latent 实验相同的数据、退化和学习率下，测量
语义支路完全冻结时声学支路的流匹配能力。Dream-7B、TIMUSE LoRA、S3
embedding/head、Whisper condition projection 都保持加载后的值；语义 K/V
在进入 acoustic flow matching 前 detach，FM 梯度只更新 acoustic Transformer
及其 Mel/time 输入输出层。

## 配置

- Stage 1：
  `configs/transfusion/dream7b_dlm_latent_timuse_lora_acoustic_only_stage1.yaml`
- Stage 2：
  `configs/transfusion/dream7b_dlm_latent_timuse_lora_acoustic_only_stage2.yaml`
- 输出：
  `runs/transfusion_dream7b_dlm_latent_timuse_lora_acoustic_only/stage{1,2}`
- Clean：此前已完成 DNSMOS OVRL > 3.40 筛选的 Emilia；noise：DNS + DEMAND
  + ESC-US + Sound of Traffic 合并清单，排除 ESC-50。
- FM 条件：`dlm_latent`；DLM 仍执行 2 步 masked/denoising forward，但不更新
  语义参数；FM 推理步数仍为 8，训练阶段不使用 `cfg_strength`。
- `cond_drop_prob=0.2`，`pred_condition_prob=0.0`；CFG/drop 只屏蔽 S3
  的 attention 可见性，noisy Mel、Whisper 和 BOS 保留。
- OOM 试跑表明 76,800 Mel frames/卡在首个 batch 需要额外约 2.87 GiB，因此
  正式配置将每卡动态上限降为 38,400 Mel frames，最长仍为 30 s，不做内部微批
  拆分；8 卡单机的 global frame cap 为 307,200 frames/update、无梯度累积。
- 为保持原计划总帧量，Stage 1 改为 update 0--60,000，semantic/acoustic LR `5e-5 / 1e-4`，warmup
  `2000 / 2000`。
- Stage 2：从 60,000 接续到累计 120,000，semantic/acoustic LR `1e-5 / 2e-5`，
  warmup `0 / 0`。语义 LR 为可比性保留，但语义优化器参数组为空。
- 每 10,000 步保存，W&B offline，TensorBoard 为可选。

原始请求中的“Stage 1 30k / Stage 2 60k”按累计 curriculum 约定配置；因 OOM
将帧预算减半后，更新数加倍为 Stage 1 60k / Stage 2 累计 120k，使两阶段
总帧量仍与原 30k→60k 计划相当。

## 启动命令

本地 8 卡容器：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
export WANDB_MODE=offline PYTHONUNBUFFERED=1
python scripts/train_transfusion_two_stage.py \
  --step-plan 30k_60k \
  --num-processes 8 \
  --stage1-config configs/transfusion/dream7b_dlm_latent_timuse_lora_acoustic_only_stage1.yaml \
  --stage2-config configs/transfusion/dream7b_dlm_latent_timuse_lora_acoustic_only_stage2.yaml
```

提交前配置解析已确认：8 processes、每卡 38,400 frames、无 accumulation、
Stage 1 `60000`、Stage 2 `120000`、条件丢弃 `0.2`、以及上述两阶段学习率和
warmup。启动后需记录容器、PID/日志路径、首个 `TF_STEP` 的耗时和显存峰值；若
发生 OOM，优先降低真实动态帧上限并按相同比例增加 update，而不是引入微批累积。

## 提交记录

- 2026-10-18：停止旧的本地 `transfusion_fast_8npu_20261009` 进程组，8 个
  rank 均已退出，`npu-smi` 确认 8 张 NPU 无运行进程。
- 2026-10-18：在本地容器 `495519a6f877`
  （`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`）
  启动 8 卡任务。控制器 PID 为 `19925`，accelerate launcher PID 为 `19947`，
  训练 rank 为 `19956`--`19963`；主日志为
  `runs/transfusion_dream7b_dlm_latent_timuse_lora_acoustic_only/launch.log`。
  启动后 8 个 rank 均已完成 Dream/TIMUSE 权重加载并位于同一节点
  `szaic-hpc-debug-0003`；当前正在完成 NPU 初始化，尚未出现 OOM 或 traceback，
  等待首个 `TF_DATA_READY/TF_STEP`。
- 首次启动在模型加载完成后发现继承配置里的 duration index 旧路径错误，8 个
  rank 已正常退出且没有生成 checkpoint；已将新配置固定到现有
  `runs/cfm_emilia_uniform_30k60k_8npu_20261009/source/duration_index.json`，
  以同一输出目录重新启动，首次失败日志保留在 `launch.log`。
- 由于失败尝试已写入 Stage 1 的启动审计文件但没有 checkpoint，降帧预算后的
  正式重试使用输出根目录
  `runs/transfusion_dream7b_dlm_latent_timuse_lora_acoustic_only_38400f`，保留前两次
  日志目录不覆盖。
- 降帧重试当前运行正常：控制器 PID `28850`，accelerate launcher PID `28851`，
  rank PID `28860`--`28867`，同一节点 `szaic-hpc-debug-0003`。截至登记时已完成
  Stage 1 update 7；首步后显存峰值约 31.0 GiB、后续峰值约 34.2 GiB，step
  时间约 15--21 s，未再出现 OOM。`devices_rank*.json` 已确认 semantic、
  condition encoder、S3 embedding/head 的 trainable 参数均为 0，acoustic
  trainable 参数为 411,107,328。

## 冻结语义支路性能排查与 10 秒重测配置（2026-10-18）

旧的本地 8 卡进程已停止，停止时 Stage 1 约为 update 4405；旧输出和日志保留。
排查确认 FlashAttention/NPU fused attention 已启用，主要额外耗时来自冻结 Dream
仍执行 checkpoint、LoRA 双 GEMM，以及没有训练意义的 4097 类 DLM head/CE。

本次加入冻结语义专用快路径：

- Dream 语义 forward 在 `no_grad + eval` 下执行，关闭冻结支路的 checkpoint 和
  dropout；
- TIMUSE LoRA 在模型搬到 NPU 后一次性合并，forward 只保留一个线性 GEMM，原始
  base/adapter 参数仍保留在 checkpoint state dict；
- `semantic_fm_conditioning=dlm_latent` 仍返回同一 masked-DLM K/V，但 acoustic-only
  模式跳过不参与更新的 DLM logits/CE；FM 仍只训练 acoustic branch；
- 新配置把动态组批 `batch.max_seconds` 和数据窗口设为 `10.0`。这是最长 chunk
  10 秒的上限，组批仍按实际音频长度变化，不是固定 10 秒 padding。

新配置：

- `configs/transfusion/dream7b_dlm_latent_timuse_lora_acoustic_only_fast10s_stage1.yaml`
- `configs/transfusion/dream7b_dlm_latent_timuse_lora_acoustic_only_fast10s_stage2.yaml`
- 预期输出：`runs/transfusion_dream7b_dlm_latent_timuse_lora_acoustic_only_fast10s/stage{1,2}`

本地 8 卡、3 update timing probe 使用同一 38,400 frames/卡上限完成；稳定步耗时
约 `11.9--12.0 s`（首步编译约 `21--28 s`），峰值显存约 `46--49 GiB`，8 个 rank
均在 `szaic-hpc-debug-0003`。旧运行最近 500 步均值约 `15.0 s`，此次稳定路径约
快 `20%`；该对比同时包含最长 chunk 从 30 秒收紧到 10 秒带来的长样本波动收敛。
该 probe 使用 `/tmp/transfusion_dream7b_fast10s_opt_bench`，没有写正式 checkpoint。
