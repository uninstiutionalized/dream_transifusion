# Transfusion Dream-7B DLM 实验启动说明

> 2026-11-30归档说明：Dream Transfusion专属配置已按用户要求删除，本文保留历史实验参数和结果，旧启动命令不再作为当前入口。见[本次清理记录](inventory_20261130/CLEANUP.md)。

请在 `dream-gsr` 仓库启动两个独立的 8 卡 Transfusion 实验。

## 启动约束

- Ascend 910B4；
- 每个实验使用一个 VC task：`--num-task 1 --gpu-per-task 8`；
- 容器内使用 `accelerate launch --num_processes 8`；
- 不拆成 8 个 VC task，不指定固定节点；
- 镜像：
  `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`；
- W&B 使用 offline；
- 不加 `--smoke`；
- 两个实验使用独立输出目录。

## 公共环境

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
export WANDB_MODE=offline PYTHONUNBUFFERED=1
```

## 实验 A：DLM latent

```bash
python scripts/train_transfusion_two_stage.py \
  --step-plan 20k_40k \
  --num-processes 8 \
  --stage1-config configs/transfusion/dream7b_dlm_latent_timuse_lora_stage1.yaml \
  --stage2-config configs/transfusion/dream7b_dlm_latent_timuse_lora_stage2.yaml
```

输出目录：

`runs/transfusion_dream7b_dlm_latent_timuse_lora/stage{1,2}`

FM 使用 DLM masked/denoised latent K/V。

## 实验 B：predicted-token KV

```bash
python scripts/train_transfusion_two_stage.py \
  --step-plan 20k_40k \
  --num-processes 8 \
  --stage1-config configs/transfusion/dream7b_predicted_token_kv_timuse_lora_stage1.yaml \
  --stage2-config configs/transfusion/dream7b_predicted_token_kv_timuse_lora_stage2.yaml
```

输出目录：

`runs/transfusion_dream7b_predicted_token_kv_timuse_lora/stage{1,2}`

FM 使用 DLM 预测的 S3 token 重新编码后的 K/V。

## 最终参数

- Dream-7B 语义支路，预加载 TIMUSE Stage 2 LoRA，LoRA 继续训练；
- 声学支路 28 层、hidden size 1024、16 个 Q heads、4 个 KV heads，全参数训练；
- Stage 1：20,000 步；Stage 2：从 20,000 接续到累计 60,000 步；
- 每 10,000 步保存 checkpoint；
- Stage 1 semantic/acoustic LR：`5e-5 / 1e-4`；
- Stage 2 semantic/acoustic LR：`1e-5 / 2e-5`；
- Stage 1 warmup：语义和声学各 2,000 步；Stage 2 warmup：0；
- `cond_drop_prob=0.2`，只丢 S3 可见性；
- 实验 A `pred_condition_prob=0.0`；实验 B `pred_condition_prob=0.8`；
- Dream 推理 2 步，FM 推理 8 步，CFG strength `0.5`；
- 每卡动态 batch 上限 76,800 Mel frames，最长 10 秒，不做微 batch 拆分；
- clean source 按 canonical duration index 的保留时长加权，按 CFM 动态时长分桶后随机组 batch；
- Clean 使用此前 DNSMOS OVRL > 3.40 的 Emilia 清单；
- Noise 使用 DNS + DEMAND + ESC-US + Sound of Traffic 合并集，排除 ESC-50。

Transfusion 训练入口中的 TensorBoard 是可选依赖；W&B offline 和 JSONL 日志仍然记录。若当前只有 8 张空闲 NPU，两个实验依次提交即可，不要改成 4 卡或多 VC task。

## 提交记录（2026-10-18）

两个任务均按上述配置提交为单 VC task、8 NPU，未指定固定节点：

| 实验 | Job | Task | 当前状态 |
|---|---|---|---|
| DLM latent | `job-179226425312844149793-guxiaoyu` | `job-179226425312844149793-guxiaoyu-master-0` | `Waiting`，原因 `WaitQuotaGPU` |
| predicted-token KV | `job-179226425304612679617-guxiaoyu` | `job-179226425304612679617-guxiaoyu-master-0` | `Pending` |

提交资源均为 80 CPU、480 GiB、8 NPU，镜像为
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
任务由调度器自动分配节点；尚未分配节点，也尚未产生训练日志或 checkpoint。

## Debug 记录（2026-10-18）

首轮失败的根因不是分布式启动，而是两个 Stage 1 配置中的 `duration_index` 误指向
不存在的 SenSE 路径。已将配置改为 Dream-GSR 内实际清单对应的索引，并生成完整 Emilia
索引 `runs/transfusion_clean_durations_emilia_full_20261018/index.json`（8,553,229 条）。

随后用完整 stdout/stderr、Python fault handler、Accelerate debug 和
`TORCH_DISTRIBUTED_DEBUG=DETAIL` 重跑。DLM latent 与 predicted-token KV 都能完成 8 个
rank、Dream/Whisper/TIMUSE LoRA 加载，并在首个真实 batch 进入训练；两者随后都因显存不足退出：

- DLM latent debug：`job-179231727521725125145-guxiaoyu`；
- predicted-token KV debug：`job-179231727521700833823-guxiaoyu`；
- 日志分别为 `runs/debug_transfusion_dlm_latent_timuse_v4_20261018/debug.log` 和
  `runs/debug_transfusion_pred_token_kv_timuse_v4_20261018/debug.log`。

两份日志的错误一致：每卡 `frames_per_rank=76800` 的首个反向需要额外约 2.87 GiB，
当时已经分配约 50.7–52.2 GiB、只剩约 2.4–2.9 GiB，因此 NPU OOM；没有完成任何优化器更新，
也没有生成 checkpoint。正式配置仍保留原来的 76,800 帧上限，未擅自降低训练配方。
若要继续正式训练，需要把每卡帧预算降到能通过首步的值（建议先用 38,400 帧做 debug），
这会改变有效 batch 与训练配方，应单独确认后再改正式配置。

## 二次 Debug（2026-10-18）

为定位显存边界，保留正式配置不变，新增 `frames_per_rank=19,200` 的临时调试配置：

- DLM latent：`configs/transfusion/debug_dream7b_dlm_latent_timuse_19200_stage{1,2}.yaml`
- predicted-token KV：`configs/transfusion/debug_dream7b_predicted_token_kv_timuse_19200_stage{1,2}.yaml`

两个任务均使用单 VC task、8 NPU、80 CPU、480 GiB，未指定节点，由调度器自动分配；输出分别为
`runs/debug_dlm_latent_19200_20261018/` 和 `runs/debug_pred_token_kv_19200_20261018/`。

- DLM latent：`job-179231833275994021448-guxiaoyu`，完成首步并连续完成 4 步后主动停止；首步 `loss=54.1661`，峰值已分配显存约 40 GiB、峰值 reserved 约 47.5 GiB。
- predicted-token KV：`job-179231835708648436297-guxiaoyu`，完成首步后主动停止；首步 `loss=54.1516`，峰值已分配显存约 46.3 GiB、峰值 reserved 约 52.1 GiB，生成 token 数 94,337。

因此，当前镜像和 8 卡分布式启动、数据索引、模型加载及首步训练均正常；`frames_per_rank=38,400` 仍会在首步反向 OOM，而 `19,200` 可以运行。正式 76,800 帧配置尚未修改，也未开始正式长训。
