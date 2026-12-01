# Dream DLM → FM semantic conditioning variants

> 2026-11-30归档说明：Dream Transfusion专属配置已按用户要求删除，本文保留历史实验参数和结果，旧启动命令不再作为当前入口。见[本次清理记录](inventory_20261130/CLEANUP.md)。

本实验登记两种 Transfusion 的语义条件路径。两种配置都使用 Dream-7B
作为语义分支、28 层 1024-hidden acoustic Transformer、Dream 原生双向 masked
DLM 目标，以及不 detach 的 semantic K/V。这里登记的是实现和实验入口，尚未
包含正式训练指标。

## A：DLM masked/denoised latent

- Stage 1：`configs/transfusion/dream7b_dlm_latent_stage1.yaml`
- Stage 2：`configs/transfusion/dream7b_dlm_latent_stage2.yaml`
- 输出目录：`runs/transfusion_dream7b_dlm_latent/stage{1,2}`
- `model.semantic_fm_conditioning: dlm_latent`
- 训练 FM 使用计算 DLM loss 的 masked S3 forward 所产生的逐层 K/V；FM
  梯度沿该 K/V 回到 Dream。
- 推理 FM 使用 `generate_dlm` 最后一次 masked/denoising forward 的逐层
  K/V，在最后一批 token commit 前直接取 latent，不再追加完整 token 的
  re-encode。
- 因而该版本保留 mask embedding 作为语义 latent 的一部分；训练和推理
  都是 masked-DLM latent 条件。

## B：predicted-token K/V

- Stage 1：`configs/transfusion/dream7b_predicted_token_kv_stage1.yaml`
- Stage 2：`configs/transfusion/dream7b_predicted_token_kv_stage2.yaml`
- 输出目录：`runs/transfusion_dream7b_predicted_token_kv/stage{1,2}`
- `model.semantic_fm_conditioning: predicted_token_kv`
- 训练先运行无梯度 DLM masked decoding 得到离散预测 S3 token，再用这些
  预测 token 重新执行 semantic forward；第二次 forward 保留 autograd，FM
  梯度可以经过预测 token 的 embedding/K/V 回到 Dream。
- 推理先完成同样的 DLM masked decoding，再用最终预测 token 重新编码 K/V，
  然后进入 FM。训练和推理都使用 predicted-token re-encoding，不会把 GT
  S3 token 偷换成 FM 条件。
- 非 CFG-drop 的训练样本统一按 predicted-token 条件统计；`cond_drop_prob`
  仍只屏蔽 S3 的 attention visibility，Whisper、BOS 和 noisy Mel 保留。

## 共同设置

- Dream DLM：`inference.semantic_steps: 2`；FM：`inference.steps: 8`。
- Stage 1/2 边界：50,000 update；Stage 2 目标 150,000 update。
- 条件丢弃：`cond_drop_prob=0.2`；A 使用 `pred_condition_prob=0`，B 使用
  `pred_condition_prob=0.8`（B 的实现会把所有非 null 行统一为 predicted
  token 条件）。
- `semantic_fm_grad=true`，semantic/acoustic 学习率保持独立。

## C：TIMUSE Dream-7B LoRA 初始化（待 guxiaoyu 启动）

为测试已有 TIMUSE 语义能力对 Transfusion 的影响，新增两组独立的两阶段
入口。原 A/B 配置继续保留 50k→150k 的随机 LoRA 初始化；下面的入口使用同一
个已完成的 TIMUSE Stage 2 Dream checkpoint，但不会复用其优化器、条件编码器或
audio embedding/head。

| FM 条件 | Stage 1 配置 | Stage 2 配置 | 输出目录 |
| --- | --- | --- | --- |
| `dlm_latent` | `configs/transfusion/dream7b_dlm_latent_timuse_lora_stage1.yaml` | `configs/transfusion/dream7b_dlm_latent_timuse_lora_stage2.yaml` | `runs/transfusion_dream7b_dlm_latent_timuse_lora/stage{1,2}` |
| `predicted_token_kv` | `configs/transfusion/dream7b_predicted_token_kv_timuse_lora_stage1.yaml` | `configs/transfusion/dream7b_predicted_token_kv_timuse_lora_stage2.yaml` | `runs/transfusion_dream7b_predicted_token_kv_timuse_lora/stage{1,2}` |

两组均从
`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`
读取 `model_trainable` 中的 Dream decoder LoRA A/B 张量（28 层、self-attention
和 MLP 的 all-linear，r=64、alpha=128、dropout=0.05）。加载器将旧 PEFT 名称
映射到 Transfusion 的 `semantic.decoder.layers.*.lora_a/lora_b`，并保持这些
参数 `requires_grad=true`；旧 checkpoint 的 Whisper condition encoder、audio
embedding、audio output head 和优化器状态均忽略。`model.timuse_lora_path` 是
配置入口，训练控制器会在启动各 rank 前把该大文件复制到节点本地一次。

新实验固定 Stage 1 到 update 20,000、Stage 2 到 update 60,000，每 10,000 步
保存。Stage 1 使用 semantic/acoustic LR `5e-5/1e-4`、warmup `2000/2000`；
Stage 2 使用 `1e-5/2e-5`、warmup `0/0`；`cond_drop_prob=0.2`，A/B 的
`pred_condition_prob` 分别为 `0/0.8`。推理保留 Dream 2 步、FM 8 步、
`cfg_strength=0.5`。截至本登记尚未提交 VC 任务，暂无 job ID、节点或指标。

启动前的单机四卡入口（仅记录命令，不在本次登记执行）为：

```bash
python scripts/train_transfusion_two_stage.py --step-plan 20k_40k --num-processes 4 \
  --stage1-config configs/transfusion/dream7b_dlm_latent_timuse_lora_stage1.yaml \
  --stage2-config configs/transfusion/dream7b_dlm_latent_timuse_lora_stage2.yaml
```

将两个配置名替换为 `dream7b_predicted_token_kv_timuse_lora_stage1/2.yaml`
即可启动 B；VC 仍应使用单 task 单机多卡模板，并在提交前报告上面的实际 LR、
warmup、`cond_drop_prob`、NPU 数量和输出目录。

两组的 `data.config` 均固定为
`configs/data/emilia_ovrl340_noise_full.yaml`：其中 Emilia clean 就是此前
已经完成 DNSMOS OVRL > 3.40 筛选的 14 个 packed source，不再重复筛选；
noise 使用 DNS、DEMAND、ESC-US 和 Sound of Traffic 的合并清单（ESC-50
排除）。

`gt_clean` 仍作为历史兼容模式保留。它只适用于训练时的 oracle clean S3
conditioning；Dream 推理不存在 GT token，因此推理会固定使用预测 token
re-encoding，不能把 `gt_clean` 作为新的端到端对齐实验。
