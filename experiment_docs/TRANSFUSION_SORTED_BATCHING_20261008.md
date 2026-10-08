# 2026-10-08 Transfusion 按时长组 batch

本页为固定条数排序方案的历史记录；该训练路径现已删除。当前动态帧预算、
4/8 卡累积对应关系及正式任务见[全参帧训练记录](TRANSFUSION_FRAME_TRAINING_20261008.md)。

本页记录的历史两阶段入口启用 `data.batching: duration_sorted`。此前 Transfusion 使用随机固定条数 batch，
虽然旧 pair sampler 支持分桶，但 Transfusion 重建 DataLoader 时未保留其 batch sampler。
本次把实际 batch sampler 接入训练及 Accelerate，保留每卡 2 条、四卡 global batch=8。
这实现了与 SenSE 相同的“相近时长放在一起”的目的；尚未改成 SenSE 按帧预算、每批条数可变的动态 batch。

## 抽样与排序

1. 按现有英/中/其它语言 7:2:1 概率抽文件，各语言组内文件等概率、有放回。
2. 每个窗口抽取 256 个 global batch，四卡时为 2048 条。
3. 按 `min(原始索引时长, 10 秒裁剪上限)` 排序，将相邻样本组成 global batch。
4. 打乱 batch 顺序，并打乱同一个 global batch 内分配给各 rank 的样本。
5. Accelerate 每个 rank 获取 2 条，同一步的各卡音频长度也相近；音频仍由旧 pair loader 解码、
   重采样、随机裁剪、在线退化及补零。排序只改变顺序，不改变抽样概率。

每 epoch 100000 次抽样，按 `seed + epoch` 确定文件序列；只保留完整 global batch。
续训按 update 和梯度累积推算 epoch/偏移，恢复文件选择顺序。
在线退化、裁剪及 worker 预取队列不保证中断前后逐比特一致。
显式文件读取失败会报错，不以随机文件替代而悄悄破坏时长分组。

## 数据与配置

clean 仍为 Emilia + MLS，共 8,942,841 条 / 25,288.681410 原始小时，
OVRL >3.40、原始索引时长 0.5–30 秒（含端点），详见
[语言抽样记录](TRANSFUSION_LANGUAGE_SAMPLING_20261008.md)。noise/RIR 和两阶段退化策略不变。
数据配置：`configs/data/emilia_mls_ovrl340_duration_lang721.yaml`。

`scripts/pack_clean_durations.py` 将 21 个清单的时长按文件索引顺序保存为只读 float32 mmap：
`runs/transfusion_clean_durations_20261008/index.json`，二进制总计 35,771,364 字节。
生成及加载检查文件数、清单路径和原始清单 SHA，避免时长与路径错位；更换成员后须生成新索引。

当前四个 `qwen3_06b_prefix[_no_noisy]_stage{1,2}.yaml` 及默认别名启用排序。
新生产输出：`runs/transfusion_qwen3_06b_prefix[_no_noisy]_emilia_mls340_dur05_30_lang721_sorted_stage{1,2}`。
前一版随机 batch 配置保存在 `*_stage{1,2}_random_batch.yaml`；旧 checkpoint 不隐式切换组批策略。
历史 all-clean、CFM 和 Bridge 配置未修改。

Stage 1 仍为 50k 步，语义/声学峰值 LR=5e-5/1e-4，各 warmup=1000；
Stage 2 新增 100k、累计 150k，LR=1e-5/2e-5，各 warmup=0。
两阶段 cond_drop_prob=0.2、pred_condition_prob=0.2；训练不适用 cfg_strength。

## 验证

主机 5 项单元测试通过，覆盖抽样分布、重排前后样本集合、跨 rank 顺序、epoch、尾批、
索引校验、配置继承及旧 checkpoint 策略保护。
真实库存索引抽样 200000 条（不解码）结果：

| 项目 | 结果 |
| --- | ---: |
| 英语 / 中文 / 其它 | 70.172% / 19.8035% / 10.0245% |
| 随机 batch 的补零占比 | 12.1394% |
| 排序 batch 的补零占比 | 0.06288% |
| 同一步跨四卡按最长样本计的补零占比 | 0.14602% |

指标为 `1 - 有效秒数 / 补零后总秒数`，只估算音频长度，不代表端到端加速倍数。
结果：`runs/transfusion_sorted_batching_20261008/metadata_check.json`。

Ascend 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
分区 `pdgpu-sjtu-ai`，固定 `szaic-mlops-npu-0005`，单 VC task、home 同绝对路径挂载。
每 rank CPU 线程=4，batch=2。单卡资源 8 CPU / 96G / 1 NPU；四卡资源 16 CPU / 192G / 4 NPU。
模型短测两阶段各 1 步（累计 1→2）、裁剪上限 2 秒；真实 loader 独立测试使用生产 10 秒上限。
Stage 1 初始化本地 Qwen3-0.6B-Base，首步 warmup 后实际 LR=5e-8/1e-7；
Stage 2 初始化测试 Stage 1 的 `model_1.pt`，实际 LR=1e-5/2e-5。
无推理输出，ODE 采样步数不适用；短测强制覆盖 GT/predicted/drop 条件。

| parent job ID | 状态 | 输出 |
| --- | --- | --- |
| `job-179143585640841457019-chenguanyu` | Completed，7m05s；22 tests、真实 loader、两阶段 update 1→2、设备/梯度审计通过 | `runs/transfusion_sorted_batching_20261008/single/` |
| `job-179143615573004446217-chenguanyu` | Completed，8m01s；四 rank 真实 loader、两阶段 update 1→2、设备/梯度审计通过 | `runs/transfusion_sorted_batching_20261008/four/` |

任务 ID 为 parent ID 加 `-master-0`。任务顺序：相关 pytest →
`scripts/verify_transfusion_batching.py --real-loader`（真实路径核对、epoch=0、epoch=3 跳过3批、NPU gather）→
`scripts/train_transfusion_two_stage.py --num-processes 1 --stage1-config configs/transfusion/smoke_stage1.yaml --stage2-config configs/transfusion/smoke_stage2.yaml --smoke --output-root runs/transfusion_sorted_batching_20261008/single/train`。
模型/优化器 checkpoint 为 `<输出>/train/stage{1,2}/model_{1,2}.pt`，设备审计及逐 rank loss 同目录。
四卡任务先用 `accelerate launch --multi_gpu --num_machines 1 --num_processes 4 --num_cpu_threads_per_process 4`
启动同一个真实 loader 检查，再将控制器的 `--num-processes` 改为 4、`--output-root` 改为 `four/train`。

每 rank 的 `loader_rankN.json` 保存 13 批真实路径和本地/全局时长：epoch 0 全部 8 批，
epoch 3 跳过前 3 批后剩余 5 批。核对了四 rank 的 hostname 一致、device 分别为 npu:0–3，
NPU gather 的时长数组与各 rank 实际长度拼接一致，文件选择与预期 ticket 完全一致。
Stage 2 的四 rank 均记录 `TF_RESUME update=1` 和 `TF_BATCHING skipped_batches=1`，
最后全部 `TF_COMPLETE update=2`，控制器记录两个 `TF_CURRICULUM_STAGE_COMPLETE`。

全部 10 个训练更新（单卡两阶段各1个、四卡两阶段各4个 rank）loss 有限；
运行时检查全部可训练参数梯度存在、有限、位于对应 NPU。
`devices_rankN.json` 确认两条 Qwen 支路、投影、Whisper 和 S3 处于对应 NPU，
仅原有频谱 DSP 在 CPU。本次未改动前端设备放置。
四个 `model_1.pt` / `model_2.pt` 均完成保存，单个约5.92GB；Stage 1 checkpoint 已通过实际恢复验证。

首步 `step_s` 单卡约50秒、四卡各 rank 约52–54秒，包含新进程启动数据 worker、
首次算子编译及强制预测条件，不能用作稳态吞吐数据。本次没有启动生产长训练。
