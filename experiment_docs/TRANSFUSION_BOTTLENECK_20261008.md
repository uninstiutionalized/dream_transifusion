# Transfusion 10 秒训练耗时诊断（2026-10-08）

> 后续状态：用户认为该训练周期不可接受，2026-10-08 17:19 要求先停止实验。
> 正式任务已停止于最后记录 update 185；下文为停止前的诊断与线性估计，
> 不代表任务仍在运行。停止详情见[正式实验记录](TRANSFUSION_10S_DIRECT_BATCH_20261008.md)。

本次回答“为什么慢、全程要多久”，只增加独立诊断脚本和记录；
不修改正在运行的正式模型、训练参数、预算或任务。
正式实验见[10 秒直接组批记录](TRANSFUSION_10S_DIRECT_BATCH_20261008.md)。

## 当前训练周期

2026-10-08 16:57（北京时间），正式 rank0 已到 update 124。
最近 50 步平均 21.1019 秒、P50 21.1810 秒，平均数据等待 0.1054 秒。
4 卡 / 每次 38400 帧 / 累积两次 / Stage 1 100000 + Stage 2 200000 次更新：

| 阶段 | 按当前 Stage 1 速度估计 |
| --- | ---: |
| Stage 1 全阶段 | 24.42 天 |
| Stage 2 全阶段 | 48.85 天 |
| 总计 | 73.27 天 |

从当前进度线性外推，约 2026-11-02 完成 Stage 1、2026-12-20 完成全部。
未计 checkpoint/验证额外耗时、故障和资源中断；Stage 2 hard 策略长期速度未测。
因此是连续运行的近似计算时长，不是承诺的完成日期。
取消两次累积、保持相同帧量，步数约翻倍，预计不能显著缩短总周期。
同机 8 卡、保持每卡 38400 帧、取消累积的理想线性估计约 36.6 天，未经八卡实测。

最新 CFM 对照在 update 2046 时最近 50 步均值 4.4327 秒；
配置为 8 卡 / 76800 帧 / 最长 30 秒，不能仅用秒/update 当作等工作量比较。

## 独立诊断参数与产物

- 主机 `szaic-hpc-debug-0003`；本地独立 1 NPU / 4 CPU 线程。
- 镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 模型诊断容器 `b56fe1e26145`：Completed / exit 0。
- 命令 `python scripts/debug_transfusion_step.py --output runs/transfusion_bottleneck_20261008 --batch-sizes 40 --trace`。
- 配置 `configs/transfusion/qwen3_06b_prefix_10s_stage1.yaml`，从
  `/aistor/sjtu/hpc_stor01/home/chenguanyu/llm/Qwen3-0.6B-Base` 初始化，无训练 checkpoint。
- 语义/声学两支全参，FM 联合梯度，BF16，激活 checkpoint；
  峰值 LR 5e-5 / 1e-4、warmup 各 2000，从 schedule 0 起；
  p_drop 0.2、p_pred 0、CFG 不适用。没有 AR 生成。
- 真实 Emilia/MLS 动态 sampler 的首个参考-rank batch：40 条 × 10 秒，
  在线退化；2 次预热 + 3 次稳态测量，每次单次前后向和参数更新、不累积。
- 分段 synchronize 计时不含预先取好的数据解码/在线退化，包含 DSP、S3、
  Whisper、两个 Qwen、反向传播和 Adam。随后恢复未同步方法，再采集两个 profiler step，
  其中一个预热、一个完整记录。profiler 阶段不用于替代稳态计时。
- 输出 `runs/transfusion_bottleneck_20261008/`：`config.json`、`args.json`、
  `devices.json`、`steps.jsonl`、`summary.json`、`layer_calls.json`。
- 轨迹目录 `trace/b56fe1e26145_1_20261008085423437_ascend_pt/ASCEND_PROFILER_OUTPUT/`，
  含 `kernel_details.csv`、`operator_details.csv`、`step_trace_time.csv` 和 `trace_view.json`。
- 无推理音频或质量指标输出；诊断不保存/加载任何训练 checkpoint。

## 稳态单次更新拆解

总均值 10.5464 秒，P50 10.5906 秒，allocated 峰值 38.5682 GiB。
下表各项互不重复；frontend 内部 DSP/S3 子项不再叠加。

| 项目 | 均值秒 | 占整步约 |
| --- | ---: | ---: |
| 频谱、重采样、传输、S3 前端 | 2.025 | 19.2% |
| Whisper 条件编码及投影 | 0.232 | 2.2% |
| 语义 Qwen / NTP 前向 | 0.508 | 4.8% |
| 声学 Qwen / FM 前向 | 1.410 | 13.4% |
| 反向传播（含 checkpoint 重算） | 6.198 | 58.8% |
| 裁梯度 + Adam | 0.161 | 1.5% |

底层轨迹：NPU Computing 8.5479 秒，Preparing 1.8813 秒。
主要 kernel 累计：FlashAttentionScoreGrad 2.1845 秒、FlashAttentionScore 1.5122 秒、
两类主要 MatMul 合计 1.9733 秒（另有 Addmm 等）。由实际 kernel 可确认使用了融合注意力。
语义/声学 layer forward 各 28 次；包括反向重计算后各 56 次，未见异常多次重算。
CPU host 上异步算子的计时不能直接当作其设备耗时，例如 optimizer 的 host 时间可能
包含等待前序 NPU 运算；优先使用同步分段与实际 kernel 证据。

## 与原 CFM 的成本差异及实现开销

1. 原 CFM 337993316 参数、一套 22 层 DiT；本模型实际可训练 893208196 参数，
   包括两套各 28 层的 Qwen 及投影。参数量约 2.64 倍，但这不是运行时间倍率。
2. 实际 10 秒输入：语义序列 1001（Whisper/BOS/S3），声学序列 1874（noisy Mel + x_t），
   声学每层还看 1001 语义 K/V，即 1874 queries / 2875 keys。
   CFM 的特征沿通道融合，DiT 序列约 937 帧，计算图和 attention 规模差异明显。
3. 两支全参且 FM 回传语义支路，需保存/反传语义 K/V；激活 checkpoint 还增加重算。
   CFM 也启用了 checkpoint，不能把两者全部差距归因于它。
4. 当前 Transfusion 前端仍逐条 CPU 频谱、functional 重采样；新版 CFM 的
   `PaperFrontend` 已采用 NPU 实数 STFT 和缓存 resampler，这是未复用的优化路径。
   Whisper/S3 编码器、投影、Qwen 及梯度均在 NPU，没有整个 encoder 放 CPU。
   Whisper 前端需要独立验证数值定义，不能直接用另一种 Mel 公式代替。
5. GQA 显式复制 K/V 有额外开销；下面算子对照证明可减少局部成本，尚未改正式训练。

## 原生 GQA 局部对照

独立容器 `c3b272757031`，本地 NPU 1，Completed / exit 0。
脚本 `scripts/probe_transfusion_attention_cost.py`，输出
`runs/transfusion_bottleneck_20261008/attention_probe/results.json`。
纯算子前后向，不训练模型；LR/warmup/cond_drop/CFG/初始化 checkpoint 均不适用。
每种 shape 和实现 2 次预热、3 次计时，BF16；固定随机输入和同一上游梯度。

| shape（B=40） | 当前显式复制 GQA，前后向 ms | 原生 GQA，前后向 ms |
| --- | ---: | ---: |
| 语义 Q=K=1001，causal mask | 26.574 | 25.665 |
| 声学 Q=1874 / K=2875，含 key mask | 82.227 | 71.464 |

声学算子耗时降低约 13.1%，不是整步快 13.1%，也不是整网已验收的加速。
小 shape 对照中输出和 dQ 相同，dK/dV 相对 L2 差异约 0.289%/0.286%，
符合两个 BF16 reduction 路径不同的现象；尚未覆盖真实训练梯度和全部 mask 的等价测试。
当前正式代码没有切换到这一实现。

优先优化方向是复用数值等价的 NPU 频谱、减少 attention K/V 复制与张量搬运。
现有证据不支持仅靠这些改动把 10 秒/单次前后向降到旧 CFM 的 2 秒。
要把完整周期压到更短，需要在验证工程优化后，再评估卡数、训练预算或模型结构的取舍。
