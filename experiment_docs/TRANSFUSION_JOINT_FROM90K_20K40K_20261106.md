# Dream 逐层 K/V 联合训练：90k 声学起点 + 新增 20k/40k

> 2026-11-30归档说明：Dream Transfusion专属配置已按用户要求删除，本文保留历史实验参数和结果，旧启动命令不再作为当前入口。见[本次清理记录](inventory_20261130/CLEANUP.md)。

2026-11-06。旧实验 `transfusion_dream7b_30k60k_10s_npu` 是冻结语义的声学初始化基线；
本实验启用 masked S3/DLM loss 和 Mel flow loss（各权重 1），让 flow 经过每一层的
语义 K/V 反传到 Dream LoRA。Dream 基座和 Whisper/S3 tokenizer 编码器冻结，
Dream rank-64/alpha-128 LoRA、S3 embedding/mask/head、Whisper layer mix/projector
和 28 层声学分支可训练。FM 条件为 `dlm_latent`，不插入离散 token 的重新编码。

## 初始化与计步

初始化 checkpoint（宿主机/容器相同绝对路径）：
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/transfusion_dream7b_30k60k_10s_npu/stage2/model_90000.pt`。

旧格式仅保存当时可训练的参数，所以它只包含声学权重。新的显式 `--init-checkpoint`
流程按原 checkpoint 的 seed/config/base/TIMUSE 权重重建冻结语义状态，再严格加载
全部已保存参数，最后解除语义 adapter/head 的冻结。先恢复旧 BF16 adapter 数值再升为
FP32 可训练参数；清除 LoRA 合并缓存，不将已合并权重再次叠加 adapter。
旧 optimizer、90k 计数、RNG 和数据 cursor 不恢复，新实验从 0 计步。
Stage 2 使用严格 resume，保留新实验的 Adam 状态与数据 cursor。

## 配方与数据

| 项目 | Stage 1 | Stage 2 |
| --- | --- | --- |
| 新增更新 | 20,000 | 40,000（新实验累计 60,000） |
| 语义/声学 LR | 5e-5 / 1e-4 | 1e-5 / 2e-5 |
| 语义/声学 warmup | 2000 / 2000 | 0 / 0 |
| cond_drop_prob | 0.2 | 0.2 |
| pred_condition_prob | 0 | 0 |
| loss 权重 S3 / FM | 1 / 1 | 1 / 1 |
| 退化配置 | v2_stage1_balanced | v2_stage2_hard |

训练 `cfg_strength` 不适用；保存的推理设置为 Dream 2 步、flow 8 步、CFG 0.5，
没有命令行 CFG 覆盖。训练保存间隔 5000，不进行周期性推理质量评测。

配置：`configs/transfusion/dream7b_joint_from90k_20k40k_stage{1,2}.yaml`。
clean 清单 `configs/data/emilia_ovrl340_noise_full.yaml`，即原 DNSMOS OVRL >3.4 Emilia，
不切换 LongCat 或 ERT 三指标子集；noise 池保持原 DNS/DEMAND/ESC-US/Sound-of-Traffic。
时长索引 `runs/transfusion_clean_durations_emilia_full_20261018/index.json`。
使用统一 `frame_pairs/dynamic_frames`、最长 10 秒（超长随机截取）、时长分桶。
8 NPU，每卡最多 19200 Mel frames / 128 条，无梯度累积、无内部 batch 拆分。
预算比冻结语义基线的 38400 小：历史联合训练在 38400 OOM，19200 已验证。
因此与旧实验比较时需计入有效 batch 和总音频曝光量的差异。

## 启动与验证

启动脚本 `scripts/launch_transfusion_joint_from90k_20261106.sh`。
按用户最新要求取消 VC，改在本地节点 `szaic-hpc-debug-0003` 的现有容器
`495519a6f877` 启动单机 8 进程训练，每 rank 4 个 CPU 线程。
镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`，
项目保持原绝对路径，未设置 `ASCEND_VISIBLE_DEVICES`。
Dream/Whisper/S3/TIMUSE 及初始化 checkpoint 在启动 ranks 前各复制一次到节点本地。

启动前已通过针对 warmstart/梯度/阶段切换的 16 项 CPU 单元测试（训练镜像 PyTorch
2.6，16 passed in 16.14s；另在本机 CPU PyTorch 2.7.1 也全部通过）。本地启动后用真实模型和真实训练
录音在 NPU 分别只反传 flow 与 S3 loss，检查所有 28 层 K/V LoRA、Whisper projector/
layer mix 的非零有限梯度，以及 S3 head 的语义损失梯度。通过后自动进入 8 卡正式训练。
8 卡训练首步逐 rank 检查所有可训练参数的梯度和模型/前端设备。

输出根：
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/transfusion_dream7b_joint_from90k_20k40k_20261106/`。
启动日志 `launch.log`；梯度证据 `initialization_audit/joint_gradients.json`；
训练配置、设备/输入检查和逐步 loss 在 `stage{1,2}/config.json`、`runtime.json`、
`devices_rank*.json`、`train_rank*.jsonl`；checkpoint 为 `model_<update>.pt`。
尚未启动推理/评测，不填写推理输出或指标。未来评测使用 URGENT2026 nonblind 1023 条、
统一 10 秒/1 秒重叠、Dream 2 / flow 8 / CFG 0.5，并明确记录 checkpoint 和指标文件。

原 VC parent job `job-179393693141560908691-chenguanyu`（task 同前缀 `-master-0`）
在 Pending 时由用户要求取消，执行 `vc delete` 成功，不再等待其调度。

本地 launcher PID：`116835`，保存在输出根 `launcher.pid`，启动异常记录在
`bootstrap.log`，主日志 `launch.log`。启动命令：

```bash
docker exec -d -w /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr \
  495519a6f877 bash scripts/launch_transfusion_joint_from90k_20261106.sh
```

2026-11-06 本地真实 NPU 梯度验证完成：flow-only loss `0.59306586`，全部
28 层 K/V LoRA 梯度非零且有限，Whisper projector/layer mix 和声学层梯度正常；
S3-only loss `12.13750839`，28 层 K/V LoRA、Whisper projector/layer mix 与
S3 head 梯度正常。验证没有 optimizer update，未修改初始化 checkpoint。
证据：`initialization_audit/joint_gradients.json`。

本地正式训练已运行，controller PID `116854`，accelerate PID `117335`，
训练 rank 主进程 PID `117344`--`117351`。8 个 `TF_SETUP` 都报告
`szaic-hpc-debug-0003`，world size 8，`smoke=false`、`benchmark=false`。
截至首次交接，全部 8 rank 完成 update 6；首步 24.19 秒（初始化），
rank 0 更新 2--6 为 9.76--10.89 秒/步；第 4 步最大 Mel 长度 938 帧，覆盖 10 秒上限。
第 6 步 S3/DLM loss `11.69680`、flow loss `0.34733`，梯度有限，无 OOM/traceback。
各 rank 已生成 `devices_rank*.json`，所有可训练参数的梯度审计通过；
Dream、声学分支、Whisper/S3 输入及频谱 DSP 均在各自 NPU。
rank 0 峰值 allocated 39.79 GiB，8 rank 最大 reserved 约 45.94 GiB。
此阶段尚未到每 5000 步的保存间隔，没有宣称产生新 checkpoint。
已有 LongCat VC 训练未操作。
