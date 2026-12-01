# Transfusion fast 8-NPU training — 2026-10-09

> 2026-11-06：按用户要求暂不继续此 Qwen3-0.6B 实验，已删除
> `runs/transfusion_fast_8npu_20261009/`（含 checkpoint 和日志，约 11 GB）。
> 本文保留历史记录，下面的启动状态和产物路径不代表当前仍在运行或可用。
> 代码、配置保留；当前 Dream-7B 联合训练另见
> [新实验记录](TRANSFUSION_JOINT_FROM90K_20K40K_20261106.md)。

## 启动登记

- 运行方式：本地 Docker，单机 `szaic-hpc-debug-0003`，8 张 Ascend 910B4；不占用 VC 额度。
- 容器：`495519a6f877`，镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 入口：`scripts/train_transfusion_two_stage.py --num-processes 8`，一次控制器顺序运行 Stage 1/2。
- 输出：`runs/transfusion_fast_8npu_20261009/`。
- 初始化：Qwen3-0.6B-Base，双语义/声学支路全参数训练；没有加载 Transfusion smoke 或旧短测 checkpoint。
- 数据：Emilia + MLS，现有 `emilia_mls_ovrl340_duration_lang721.yaml`，动态时长组批，训练裁剪上限 10 秒；不是固定 10 秒填充。
- batch：每卡最多 38,400 padded Mel 帧、最多 128 条；8 卡 reference world，optimizer update 不累积，global padded cap 307,200 帧。
- 条件：`cond_drop_prob=0.2`、`pred_condition_prob=0`，GT/CFG-drop 两种模式；CFG strength 只适用于推理，训练不适用。
- fast 路径：`a800_fast_path=true`、CANN TND attention、native GQA、显式 packing backward、NPU FP32 spectral frontend、DDP `gradient_as_bucket_view=true`。
- W&B：本地 offline，项目 `Dream-GSR-Transfusion`。Stage 1 run ID `jrvwypef`，目录见
  `runs/transfusion_fast_8npu_20261009/stage1/wandb/`；同时写 TensorBoard。

## 学习率和记录

采用保守且已通过短测的起点：

| 阶段 | 语义支路 LR | 声学支路 LR | warmup | update 范围 |
| --- | ---: | ---: | ---: | ---: |
| Stage 1 | `5e-5` | `1e-4` | 各 2,000 | 0–100,000 |
| Stage 2 | `1e-5` | `2e-5` | 0 | 100,000–300,000 |

每步记录总 loss、NTP loss、FM loss、GT/drop 分组 FM、token accuracy、学习率、梯度范数、
有效帧、累计音频小时、数据/前端耗时、step time、峰值 allocated/reserved 显存和条件比例。

## 已确认启动状态

截至首次检查，8 个 rank 都进入训练并写出 `TF_STEP`，Stage 1 已到 update 8，未见 HCCL、非有限 loss 或 OOM。
首步包含编译和首次数据准备，各 rank 约 19.7–27.8 秒；后续稳定 update 约 8.2–9.4 秒。
update 8 的代表性指标为：NTP `10.2861`、FM `47.4527`、有效帧 `299,827`，峰值 allocated 约 `38.36 GiB`，
reserved 约 `47.06 GiB`。NPU 利用率约 100%，8 卡均有训练进程。

正式任务仍在运行；Stage 2 只有 Stage 1 完整 checkpoint 写出后才会自动启动。训练日志为
`runs/transfusion_fast_8npu_20261009.log`，每 rank 明细在 Stage 目录的 `train_rank*.jsonl`。

## 2026-10-09 从 update 3000 重启

按用户要求，09:51 停止原训练进程，从
`runs/transfusion_fast_8npu_20261009/stage1/model_3000.pt` 恢复模型、AdamW、RNG 和数据 cursor。
原 checkpoint 和历史日志均保留；3000 之后、停止之前的训练进度不作为此次续训起点。

- 两阶段配置 `configs/transfusion/qwen3_06b_prefix_10s_fast_stage1.yaml` 和
  `configs/transfusion/qwen3_06b_prefix_10s_fast_stage2.yaml` 都设为 `runtime.save_every: 10000`。
- 按全局 update 的 10000 整数倍保存：Stage 1 下一份为 `model_10000.pt`，
  Stage 1 终点为 `model_100000.pt`；Stage 2 周期保存从 `model_110000.pt` 至 `model_300000.pt`。
- 仍为本地 Docker 容器 `495519a6f877`，节点 `szaic-hpc-debug-0003`，8 NPU；
  使用上文登记的 Ascend CFM 镜像，无 VC job ID。控制器容器 PID 为 `6528`。
- 单卡 38400 帧、accumulation=1；目标仍是 Stage 1 100000、Stage 2 再训练 200000 步。
- 学习率仍为 Stage 1 语义/声学 `5e-5 / 1e-4`、warmup 各 2000 步（恢复时已完成）；
  Stage 2 为 `1e-5 / 2e-5`、warmup 为 0。`cond_drop_prob=0.2`、`pred_condition_prob=0`，
  `cfg_strength` 对训练不适用。
- 恢复使用同一输出根目录；checkpoint 已由控制器先复制到节点本地再供 8 个 rank 加载。
- 本次控制台日志：`runs/transfusion_fast_8npu_20261009_restart3000.log`。
  原 `train_rank*.jsonl` 继续追加，所以读取这些文件时应区分重启前后重复的 update。
  W&B 保持 offline，重启会创建独立 run，旧 run 保留。

启动命令（在原训练容器内 source Ascend 环境后执行）：

```bash
python scripts/train_transfusion_two_stage.py --num-processes 8 \
  --stage1-config configs/transfusion/qwen3_06b_prefix_10s_fast_stage1.yaml \
  --stage2-config configs/transfusion/qwen3_06b_prefix_10s_fast_stage2.yaml \
  --output-root runs/transfusion_fast_8npu_20261009 --resume
```

两阶段配置与恢复计划已通过 dry-run 校验；启动后的实际训练状态待核验。

## 2026-10-11 从 update 10000 续训

2026-10-10 11:48 完成 update 12349 后，原任务在 11:57 因 rank 3 报
`ACL stream synchronize failed, error code:507014` 退出。异常在频谱前端调用处
暴露，底层原因尚未确定；停止前 loss 和梯度有限。最后保存的是
`stage1/model_10000.pt`，因此本次从 10000 恢复，10001–12349 将重新训练。

2026-10-11 17:14（Asia/Shanghai）按用户要求，在确认本地八卡空闲后启动续训：

- 节点 `szaic-hpc-debug-0003`，本地 Docker 容器 `495519a6f877`，8 NPU；
  镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 无 VC job ID；本次两阶段控制器宿主机 PID `961036`，通过 `docker exec --detach`
  启动，不依赖交互终端存活。
- 恢复源 `runs/transfusion_fast_8npu_20261009/stage1/model_10000.pt`，已确认包含模型、
  AdamW、scheduler、8 个 rank 的 RNG 和数据 cursor `[59, 29]`。控制器先将权重与
  checkpoint 复制到节点本地，再启动八个 rank。
- 继续使用本文件登记的 fast Stage 1/2 配置、Emilia+MLS EN:ZH:其他=7:2:1
  数据、10 秒裁剪、每卡 38400 padded Mel 帧/最多 128 条、accumulation=1。
- Stage 1 峰值语义/声学 LR `5e-5 / 1e-4`，warmup 各 2000 步，恢复时已完成；
  第 10001 步实际 LR `4.926413441837816e-5 / 9.852826883675633e-5`。
  Stage 1 目标 100000 步；Stage 2 再训 200000 步，累计到 300000 步，
  LR `1e-5 / 2e-5`、warmup=0。
- `cond_drop_prob=0.2`、`pred_condition_prob=0`、`use_noisy_mel=true`；
  `cfg_strength` 和推理采样步数不适用于本次训练。每 10000 步保存，下一份为
  `stage1/model_20000.pt`。
- 输出根目录仍为 `runs/transfusion_fast_8npu_20261009/`；本次独立控制台日志为
  `runs/transfusion_fast_8npu_20261009_restart10000_20261011.log`。
  `stage1/train_rank*.jsonl` 继续追加，读取曲线时应按恢复段区分重复 update。
  W&B 保持 offline，TensorBoard 同时记录；本次会产生新的离线 run。
- 已确认状态（2026-10-11 17:21）：八个 rank 均恢复到 update 10000，随后完成
  update 10001–10019；八卡进度一致、每步只做一次 forward/backward。
  checkpoint 本地副本为 `/tmp/transfusion-stage-resume-96ipr9m5/resume.pt`。
- update 10002–10019：rank 0 平均 9.54 秒/步，其余 rank 平均 9.61 秒/步，
  所有 rank 观测范围 8.48–10.37 秒；首步受初始化和数据加载影响为 21.03–29.85 秒。
  update 10019 总 loss 1.62508、NTP 1.20911、FM 0.41597、梯度范数 1.71423。
  19 步内 loss/梯度均有限，新启动日志没有 OOM、ACL 或 HCCL 错误。
- 八卡 allocator 峰值 allocated 38.40–38.46 GiB、reserved 54.17–57.42 GiB；
  `npu-smi` 整卡占用约 58.45–61.73 GiB（含通信/运行时），不与 allocated 混用。
  `devices_rank0.json` 至 `devices_rank7.json` 确认 Mel/Whisper 特征、S3 encoder、
  Whisper、可训练投影、语义和声学支路都在各自 NPU 上，双支路均有有效梯度。
- W&B 离线 run ID `ejmva6qg`：
  `stage1/wandb/offline-run-20261011_171746-ejmva6qg/`，W&B 文件持续增长。
  新 TensorBoard 段为
  `stage1/tensorboard/events.out.tfevents.1791710260.szaic-hpc-debug-0003.13363.0`。

启动沿用上一节控制器命令，先 source Ascend 环境，设置
`CFM_CPU_THREADS=4`、`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、
`OPENBLAS_NUM_THREADS=4`、`NUMEXPR_NUM_THREADS=4`、`WANDB_MODE=offline`。
保留原 checkpoint 和全部历史日志；本次未修改模型、训练代码或数据配置。
