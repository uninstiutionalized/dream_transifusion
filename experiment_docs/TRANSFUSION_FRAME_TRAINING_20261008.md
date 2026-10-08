# Transfusion 全参动态帧训练（2026-10-08）

状态：代码改造、70 项测试、单卡压力短测、4 卡两阶段验证均完成；正式 4 卡训练已启动并产生更新。

> 后续用户要求最长 10 秒、OOM 则减小真实 batch 并增加训练步数。
> 此文保留旧实验，当前配方见[10 秒直接组批记录](TRANSFUSION_10S_DIRECT_BATCH_20261008.md)。
> 原 job 已停止；最终持久化 update 51，尚未产生正式 checkpoint。原输出和日志保留。

## 训练量与 4 / 8 卡对应关系

用户明确选择：保持单卡帧 batch 上限以及全局有效 batch，4 卡累积两份参考 batch。
这里的 step 均指 optimizer update，微批前后向次数不计为训练步数。

| 运行方式 | 单卡每份 padded Mel 帧上限 | 每卡累积参考份数 | 全局有效帧上限 / update | Stage 1 | Stage 2 新增 | 累计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 本次 4 NPU | 76,800 | 2 | 614,400 | 50,000 | 100,000 | 150,000 |
| 对应 8 NPU | 76,800 | 1 | 614,400 | 50,000 | 100,000 | 150,000 |
| 4 NPU 不累积（未采用） | 76,800 | 1 | 307,200 | 约 100,000 | 约 200,000 | 约 300,000 |

4 卡训练会比 8 卡承担更多每卡计算量；累积后不再把 optimizer 步数翻倍。
保持有效 batch 不表示每次前后向都把 76,800 帧放进显存：内部按有界微批切分，
目前待实测的微批上限为 9,600 padded Mel 帧、16 条；不能容纳完整语音时明确报错，
不暗中裁短、跳过或缩减训练量。每个微批 loss 按它占有效 batch 的样本数比例加权，
保持原 NTP 和 FM 的逐语音平均目标，最后一次 backward 才做 DDP 同步和参数更新。

与 SenSE 的对标按音频暴露量计算。原文 SASLM 为 1.15M × 76,800 帧（100 Hz），
约 245,333 小时。当前配置 16 个采样窗口 / 1,048,576 次抽样估算每次全局更新
580,364.17 有效 Mel 帧（93.75 Hz，逐文件向下取整帧数），15 万步约 257,940 小时，比 SASLM 参考量约多 5.14%。
实际训练日志记录有效帧与音频小时；此处是名义预算估计，不是已完成训练量。
原文 CFM 350k × 153,600 帧的预算约 159,289 小时。

## 数据与模型

- clean：Emilia + MLS，8,942,841 条 / 25,288.681410 小时；DNSMOS OVRL > 3.40，原始时长 0.5–30 秒（含端点）。
- 语言按文件抽样概率 English:Chinese:其它 = 7:2:1，组内文件等概率、有放回。
- recipe：`configs/data/emilia_mls_ovrl340_duration_lang721.yaml`。
- 时长索引：`runs/transfusion_clean_durations_20261008/index.json`。
- noise / RIR 延用现有已整理库存；阶段策略为 `configs/degradation/v2_stage1_balanced.yaml` → `v2_stage2_hard.yaml`。
- 复用 CFM 的 `FrameSampler` 和 `Pairs`：65536 次抽样的窗口，按时长组批再打乱；单份参考 batch 最多 128 条，完整训练音频最长 30 秒。
- 4 个物理 rank 分别消费 8 个参考 rank 中的两份票据，文件、退化种子及游标与 8 卡逐更新一致。
- 两个 Qwen3-0.6B-Base Transformer 分支都全参训练；FM 梯度保持向语义支路传播。
- GT 概率 0.8、CFG 条件丢弃 0.2、预测 token 条件概率 0；训练及验证不触发自回归预测条件。
- noisy Mel 前缀开启；输入时间嵌入逻辑保持原样。Whisper 和 S3 为冻结编码器，但应驻留 NPU。

## 参数和启动

| 阶段 | 配置 | 语义 LR | 声学 LR | 两支 warmup | 初始化 |
| --- | --- | ---: | ---: | ---: | --- |
| Stage 1 | `configs/transfusion/qwen3_06b_prefix_stage1.yaml` | 5e-5 | 1e-4 | 1000 | Qwen3-0.6B-Base，新增层随机初始化 |
| Stage 2 | `configs/transfusion/qwen3_06b_prefix_stage2.yaml` | 1e-5 | 2e-5 | 0 | Stage 1 第 50000 步，保留 Adam、RNG、数据游标 |

两阶段 cond_drop_prob=0.2，pred_condition_prob=0。CFG strength 不适用（纯训练）。
BF16 autocast，激活 checkpoint，4 CPU 线程 / rank，W&B offline + TensorBoard。
每 5000 步保存 checkpoint；每 1000 步进行 GT/drop 固定训练样本验证。
正式模型不加载任何 smoke checkpoint。

镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
VC 使用单节点、一个 task、4 NPU，显式挂载用户 home 的同名绝对路径；不依赖本机 Docker。
正式任务源码及配置将由 `scripts/prepare_transfusion_run.py` 固化到输出目录，
模型文件和阶段衔接 checkpoint 先复制到节点本地，再供各 rank 读取。

## 验证与任务登记

纯 Python 采样与 CFM 回归共 12 项通过；覆盖帧上限、4/8 卡逐票据等价、断点游标与微批覆盖。
百万次语言抽样实测：en 0.700078964、zh 0.199900627、other 0.100020409。
结果：`runs/transfusion_frame_budget_20261008.json`。按逐文件整数 Mel 帧统计，padding 约 1.64%。

单卡 job：`job-179144295536872757898-chenguanyu`，单 task / 1 NPU，固定节点 `szaic-mlops-npu-0007`。
此前节点 0006 的 `job-179144275329646509789-chenguanyu` 持续 Pending，未运行，已取消。
镜像内 70 项测试通过（含 NPU 数值/梯度、累积等价、模式关闭、阶段/Adam 恢复）。
单卡短测输出：`runs/transfusion_frames_single9600_20261008`，目标 3 次更新，参考 world=1，
每次有效上限 76,800 帧、内部微批 9,600 帧。3 次真实更新与 GT/drop 验证均通过；
两支 Transformer 各 440,467,456 个参数全部可训练，模型参数、梯度、S3 输入输出均在 NPU。
CPU 范围仅为原有频谱 DSP，未将 Whisper/S3 编码器移到 CPU。

| 单卡诊断 update | 样本数 | 有效音频秒 | 微批次数 | step 秒 | data 秒 | 累计峰值 allocated GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1（接近 30 秒语音） | 27 | 808.39 | 9 | 50.22 | 17.22 | 16.32 |
| 2 | 128 | 809.98 | 8 | 18.21 | 0.51 | 22.41 |
| 3 | 128 | 386.98 | 8 | 9.45 | 0.12 | 22.41 |

首步含启动/编译与首次数据等待，不能作为稳态耗时；第一步长语音 backward 发生在 Adam 状态首次分配前。
峰值 reserved 26.09 GiB；无 OOM。短测强制 GT/drop 各约一半以覆盖两分支，正式任务按随机 0.8/0.2。
日志与设备审计位于该目录 `stage1/train_rank0.jsonl`、`stage1/devices_rank0.json`。

4 卡短测输出：`runs/transfusion_frames_fourcheck_v2_20261008`，balanced 2 次更新后 hard 2 次更新。
正式输出：`runs/transfusion_full_frames_4npu_20261008`，50k + 100k 次更新，内部微批上限仍为 9,600 帧。
4 卡 Stage 1 短验证完成。4 份设备审计的实际 Whisper/投影/语义/声学输入均在各自 NPU，
1744 条真实训练票据的文件、seed、source、stage 和消费游标全部匹配采样器。
第二次更新 35.48 秒，处理 4864.97 秒音频；峰值 allocated 24.44 GiB、reserved 27.43 GiB。
验证报告：`runs/transfusion_frames_fourcheck_v2_20261008/stage1/verification.json`。

Stage 2 已完成 update 3–4，继承累计音频小时及 `(0,2)` 游标，切换 hard 策略；
第二次更新 43.53 秒，处理 6394.09 秒音频，数据等待 0.33 秒。
4 rank 峰值 allocated 25.63 GiB、reserved 30.56 GiB，loss/梯度均有限，无 OOM。
`stage2/verification.json` 校验 1360 条票据与恢复位置，结束游标为 `(0,4)`。

配置中保留的旧 `data.batch_size` / `sort_window_batches` 等字段仅用于历史配置解析兼容，
当前训练入口不执行这些旧逻辑。真实累积份数为 `reference_world_size / physical_world_size`；
`optim.grad_accumulation=1` 用于禁用 Accelerate 的额外自动累积，避免在手动加权累积之上重复缩放。

4 卡 parent job：`job-179144340409717805555-chenguanyu`；
task：`job-179144340409717805555-chenguanyu-master-0`。Running，确认单 task 4 NPU，节点 0007。

4 卡任务申请 40 CPU / 384G / 4 NPU，固定 `szaic-mlops-npu-0007`，同一 task 内依次执行：

1. 从 `transfusion_frames_fourcheck_v2_20261008/source` 启动 2+2 步课程验证。
2. 对两个阶段分别运行 `scripts/verify_transfusion_acceptance.py`，确认全部 rank 的 loss 有限、
   两支 LR、NPU 设备、阶段结束 checkpoint 和更新数正确。
3. 只有以上命令全部成功，才从 `transfusion_full_frames_4npu_20261008/source` 启动正式控制器。
   正式 Stage 1 不传 `--resume`，不继承短测模型或 Adam；Stage 2 仅续接正式 Stage 1。

正常正式首步实际 LR 为 5e-8 / 1e-7，warmup 后达到表中峰值。

## 正式启动验收

正式任务已确认至少完成 update 8，四个 rank 的更新数、全局有效帧、样本数和游标一致。
`runtime.json` 明确 `smoke=false`、`stress=false`、`resume=null`，从 Qwen Base 开始；
两分支各 440,467,456 个 Transformer 参数全部训练，FM 联合梯度保持开启。
首次 1744 条文件/退化种子校验通过，设备审计确认语义/声学 BF16 输入以及
Whisper/可训练投影/S3 输入输出在各自 NPU，只有既有频谱 DSP 留在 CPU。

update 2–8（排除首次初始化/编译）：每优化器更新 **35.20–60.85 秒，P50 49.78 秒**；
动态 batch 时长和微批次数不同，耗时随实际序列长度变化。当前峰值 allocated **25.78 GiB**、
reserved **29.77 GiB**，未观察到 OOM、非有限 loss/梯度或异常数据等待。
容器内 `npu-smi` 额外确认 4 个训练进程各占一张卡，HBM 实际使用约 **32.98–33.86 GiB / 64 GiB**
（包括运行时/驱动等，并非 PyTorch allocated），设备健康状态均为 OK。
正式更新 1 的丢弃比例 0.20556；所有已观察步骤预测条件比例及生成 token 数均为 0。
8 步累计有效音频 13.66625 小时。以上为启动样本的实测，不代表完整训练的耗时分布。

输出根：`runs/transfusion_full_frames_4npu_20261008/`。

- 运行配置：`stage1.yaml`、`stage2.yaml`；固化源码：`source/`、`source_sha256.json`。
- 验收报告：`stage1/verification.json`；四份设备输入审计：`stage1/devices_rankN.json`。
- 完整逐步 NTP/FM、GT/drop 分组 FM、LR、有效帧/音频小时、耗时/显存：`stage1/train_rankN.jsonl`。
- W&B：project `Dream-GSR-Transfusion`，offline run ID `10zizd8v`；
  `stage1/wandb/offline-run-20261008_152121-10zizd8v/`，同步记录到 `stage1/tensorboard/`。
- 初始化：`/aistor/sjtu/hpc_stor01/home/chenguanyu/llm/Qwen3-0.6B-Base`；
  正式 checkpoint 首次在 update 5000 保存，短测权重不用于正式训练。
- 本次为纯训练，推理采样步数/增强音频/质量评测输出均不适用；配置中的推理默认值仍为 8 步、CFG 0.5。

后续同卡数续训（有完整 checkpoint 后）在同样的单节点 4 NPU 环境运行：

```bash
cd /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/transfusion_full_frames_4npu_20261008/source
python scripts/train_transfusion_two_stage.py --num-processes 4 \
  --stage1-config ../stage1.yaml --stage2-config ../stage2.yaml --resume
```

4/8 卡步数对应表用于同预算的新实验；精确断点续训要求保留原物理 world size 的 RNG 状态。

背景：[架构说明](../docs/TRANSFUSION_GSE.md)，[历史两阶段验证](TRANSFUSION_TWO_STAGE_20261008.md)。
