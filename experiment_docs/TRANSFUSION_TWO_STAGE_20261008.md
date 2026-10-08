# 2026-10-08 Transfusion 两阶段训练接入

本页保留最初两阶段接入的历史验证。当前全参模型、动态帧组批、4 卡累积及正式任务，
请以[全参帧训练记录](TRANSFUSION_FRAME_TRAINING_20261008.md)为准。

后续数据范围更新：当前生产入口的 clean 已仅保留 Emilia 和 MLS，且原始时长索引在 0.5–30 秒（含端点），采用新的
`*_emilia_mls340_dur05_30_lang721_sorted_stage{1,2}` 输出目录，英语/中文/其他语言按 7:2:1 抽样，
抽样后按时长组 batch，详见[当前数据记录](TRANSFUSION_LANGUAGE_SAMPLING_20261008.md)
及[组批验证](TRANSFUSION_SORTED_BATCHING_20261008.md)。
本页以下记录的是接入两阶段时的完整 clean 配方和已完成 smoke，历史输出和指标保持原样。

当前 Transfusion 训练恢复旧的 balanced → hard 数据合成课程。
沿用[刚整理的数据清单](MIXEDRATE_DATA_EMILIA_20261008.md)，clean/noise/RIR 成员与来源权重均不变，
情感/表达性来源保持此前成员，等待用户决定新筛选规则。

## 生产配置

| 项目 | Stage 1 | Stage 2 |
| --- | --- | --- |
| 配置 | `configs/transfusion/qwen3_06b_prefix_stage1.yaml` | `configs/transfusion/qwen3_06b_prefix_stage2.yaml` |
| 更新范围 | 0 → 50,000 | 50,000 → 150,000，新增 100,000 步 |
| 退化策略 | `configs/degradation/v2_stage1_balanced.yaml` | `configs/degradation/v2_stage2_hard.yaml` |
| 语义峰值 LR | 5e-5 | 1e-5 |
| 声学峰值 LR | 1e-4 | 2e-5 |
| 语义/声学 warmup | 各 1,000 | 各 0 |
| cosine 计步起点 | 全局 0 | 全局 50,000 |
| 最低 LR 比例 | 0.1 | 0.1 |
| cond_drop_prob / pred_condition_prob | 0.2 / 0.2 | 0.2 / 0.2 |
| 初始化 | Qwen3-0.6B-Base 双支路 | Stage 1 最后 checkpoint，保留 Adam 状态 |
| 保存间隔 | 10,000 步及阶段末尾 | 10,000 步及阶段末尾 |

Stage 2 学习率采用旧语义课程的五分之一降幅，并保持当前声学支路为语义支路的两倍；
两条支路的 LR/warmup 仍可单独配置。每卡 batch=2、grad accumulation=1，默认控制器 4 卡
时 global batch=8；最大音频长度 10 s，BF16，semantic LoRA r64/alpha128，acoustic 全量训练。
FM 仍可反传语义支路，NTP/FM loss、输入处时间嵌入和三种条件模式不变。
CFG strength 在训练中不适用，推理配置默认仍为 0.5、8 个采样步。

| 场景概率 | Stage 1 | Stage 2 |
| --- | ---: | ---: |
| identity | 12% | 8% |
| environmental | 53% | 37% |
| device | 25% | 25% |
| communication | 10% | 22% |
| hard_compound | 0% | 8% |

Stage 1 只用 easy/medium 难度；Stage 2 在常规场景中加入 hard，并提高设备/通信失真叠加
噪声、混响的比例。精确变体、SNR、丢包强度见上述现有策略文件，本轮未改写历史策略。
这里复用 24 kHz 版本；混合原始采样率继续由旧采样器重采样，低原始采样率的带宽退化保护保留。

## 入口、阶段切换与恢复

`qwen3_06b_prefix.yaml` 当前指向 Stage 1。关闭 noisy Mel 的入口为
`qwen3_06b_prefix_no_noisy_stage1.yaml` / `qwen3_06b_prefix_no_noisy_stage2.yaml`；
只关闭 noisy Mel 段，Whisper/BOS/S3 仍保留，两阶段模型配置必须一致。

在一个已分配 4 张 NPU 的单机 VC task 内执行一次控制器：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
python scripts/train_transfusion_two_stage.py --num-processes 4 --dry-run
python scripts/train_transfusion_two_stage.py --num-processes 4
```

控制器自动启动 Stage 1，检查其最终 checkpoint 后再启动 Stage 2；任一阶段失败都会停止，
不会拿未完成 Stage 1 的 checkpoint 进入 Stage 2。不要把控制器本身放在 accelerate launch 内。
`--no-noisy-mel` 选择两阶段的无 noisy Mel 版本，`--output-root PATH` 将结果放到
`PATH/stage1` 和 `PATH/stage2`。

中断恢复用相同参数加 `--resume`：恢复已有阶段的模型、优化器、全局 update、每 rank RNG；
已经完成的阶段跳过，Stage 2 中途恢复继续其已进行的 cosine 位置，不再次 warmup 或重置步数。
必须使用相同 world size。按旧工程约束，控制器在启动 ranks 前将所需大 checkpoint
从 NFS 复制一次至节点本地临时目录，通过 `TRANSFUSION_RESUME_CHECKPOINT` 传给训练进程。

也可手动启动单个阶段：

```bash
accelerate launch --multi_gpu --num_machines 1 --num_processes 4 --num_cpu_threads_per_process 4 \
  -m enhance_transfusion.train --config configs/transfusion/qwen3_06b_prefix_stage1.yaml
# 手动续训前同样需按 AGENTS.md 将 checkpoint 复制至节点本地并设置覆盖变量。
accelerate launch --multi_gpu --num_machines 1 --num_processes 4 --num_cpu_threads_per_process 4 \
  -m enhance_transfusion.train --config configs/transfusion/qwen3_06b_prefix_stage2.yaml \
  --resume runs/transfusion_qwen3_06b_prefix_mixedrate340_stage1/latest.json
```

生产输出为 `runs/transfusion_qwen3_06b_prefix_mixedrate340_stage1/` 和
`runs/transfusion_qwen3_06b_prefix_mixedrate340_stage2/`；无 noisy Mel 版本增加 `_no_noisy`。
每阶段保存 `config.json`、`runtime.json`、`train_rank*.jsonl`、`devices_rank*.json`、
`tensorboard/`、`model_<absolute_update>.pt` 和原子更新的 `latest.json`。
训练记录新增 `stage` 和 `stage_update`，保留原绝对 `update`。

`*_unified_data.yaml` 保存刚才的 20k unified-policy 实验，`*_clean24k_data.yaml` 和
`*_legacy_data.yaml` 保持早期数据实验可复现。旧 checkpoint 缺少阶段字段时仍按单阶段处理，
不会自动解释为已经完成 Stage 1。当前没有启动 50k/150k 长训练。

## 验证

配置继承、默认入口、两种 noisy Mel 版本、阶段边界拒绝条件、同阶段恢复、
Adam moments 保留和两条 LR 日程由 `tests/test_transfusion_stages.py` 验证。
运行原 Transfusion 与退化单测，随后运行真实 Qwen/Whisper/S3/在线数据链路的短训练。

短测试配置为 `configs/transfusion/smoke_stage1.yaml` / `smoke_stage2.yaml`：
Stage 1 一步，Stage 2 从 update=1 续到 update=2；batch=2、2 s、2 个数据 worker，
完整当前数据清单 `configs/data/mixedrate_ovrl340_emilia.yaml`。不加载推理声码器，不生成评测音频。
Stage 1 峰值 LR=5e-5/1e-4，warmup=1000，首步实际 LR=5e-8/1e-7；
Stage 2 LR=1e-5/2e-5，warmup=0。cond_drop_prob=0.2，但 smoke 显式轮转条件模式以检查梯度。
CFG strength 不适用。模型和 checkpoint 与生产架构相同，只缩短训练更新数和音频长度。

镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`；
partition `pdgpu-sjtu-ai`，固定节点 `szaic-mlops-npu-0004`，单 VC task，home 同路径挂载。
频谱 DSP 保持已有 CPU 前端；运行时审计 Whisper、S3、可训练投影、语义/声学模型和梯度所在设备。
短 smoke 用于接线和续训正确性，不足以报告稳态训练吞吐。

| 验证 | Parent job ID | NPU / CPU / 内存 | 状态 | 输出 |
| --- | --- | --- | --- | --- |
| 首轮单测 | job-179142202404082511278-chenguanyu | 1 / 8 / 96 GiB | 51 通过、1 失败，未进入训练 | job 日志 |
| 修复后单卡两阶段 | job-179142216528321092589-chenguanyu | 1 / 8 / 96 GiB | Completed；两阶段均通过 | `runs/transfusion_two_stage_smoke_single_20261008/` |
| 单机四卡两阶段 | job-179142252097802875668-chenguanyu | 4 / 16 / 192 GiB | Completed；4 个 rank 两阶段均通过 | `runs/transfusion_two_stage_smoke_four_20261008/` |

首轮单测发现 JSON 保存的科学计数法 LR 经 YAML loader 读取会成为字符串。
配置加载器已按 `.json` 后缀使用 JSON parser，确保控制器读取 `config.json` 可正确断点恢复。

单卡结果：Stage 1 update=1，NTP=10.492620、FM=46.524521；
Stage 2 从该 checkpoint 恢复到 update=2，NTP=10.682762、FM=39.462902。
Stage 1 实测 LR=5e-8/1e-7，Stage 2 首步实测 LR=1e-5/2e-5，日志明确记录 stage_update=1。
两阶段均写出约 5.51 GiB 的完整训练 checkpoint；`verify_transfusion_acceptance.py`
确认文件、各 rank 指标和设备审计有效，控制器 `--resume --dry-run` 确认已完成阶段跳过。
单卡首步含编译/首次执行的耗时约 49–50 s，不作为稳态吞吐比较。

四卡结果：调度确认单个 task 位于 `szaic-mlops-npu-0004`，world_size=4、global batch=8。
Stage 1 的四个 rank 均完成 update=1；控制器将 `stage1/model_1.pt` 复制一次至节点本地后，
四个 Stage 2 rank 均打印 `TF_RESUME update=1`，随后完成 update=2、stage_update=1。
Stage 2 实测 LR 全部为 1e-5/2e-5，NTP loss 范围 10.357450–10.825230，
FM loss 范围 33.952290–63.136871，全部有限。各 rank 首步耗时约 51–52 s，含首次执行开销。
两阶段 checkpoint 与每 rank 指标通过 `scripts/verify_transfusion_acceptance.py` 检查。
所有模型子模块、Whisper、S3 及其输入/输出均位于对应 `npu:<rank>`，必要频谱 DSP 保留 CPU；
前后向已通过训练中的全参数梯度设备/有限值审计。

最终相关单测为原 Transfusion/退化 47 项与新增课程 5 项，共 52 项通过；
四卡启动前还复验了新增 5 项（包括冻结基座路径不得在续训中改变的保护）。
所有旧单阶段 YAML 仍可加载，文档引用与语法检查通过。正式 50k/150k 训练未启动。
