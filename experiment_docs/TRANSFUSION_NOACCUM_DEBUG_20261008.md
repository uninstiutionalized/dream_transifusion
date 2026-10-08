# Transfusion 无微批拆分速度排查（2026-10-08）

用户质疑正式训练约 57 秒/optimizer update，要求不累积进行 debug。
本次只做独立诊断；正式 VC 训练不修改、不停止，不将测试模型用于正式续训。

## 已核实的实现

正式配置单参考 rank 帧预算 76800，4 卡相对 8 个参考 rank 累积两份。
此外实现还以 `micro_frames=9600, micro_max_samples=16` 切分，
实际每次 optimizer update 通常执行 16–19 个微批前后向，而非仅 2 次。
NTP/FM 均以微批样本数/总样本数加权累积，梯度目标通过单测；但吞吐影响必须独立测量。
先前只测 9600 微批就认为此设置合理，未测 76800 帧能否直接训练，依据不足。

WhisperCondition 还按完全相同的特征长度分组，以避免让 encoder 关注 padding。
真实变长 batch 可产生多个 Whisper 调用，不能用全部恰好 10 秒的固定 fixture 代替其速度。

## 诊断设置

- 主机：`szaic-hpc-debug-0003`。Docker 已恢复，2026-10-08 本轮实测可连接 daemon。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 本地独立 NPU 0/1，各 4 CPU 线程；与 VC 正式节点 `szaic-mlops-npu-0007` 分离。
- Qwen3-0.6B-Base 初始化，semantic/acoustic full，FM 保持语义梯度；BF16 + 原激活 checkpoint。
- nominal LR semantic=5e-5, acoustic=1e-4；warmup 均 1000，本次从 schedule step 0 起。
- cond_drop_prob=0.2，pred_condition_prob=0，CFG 不适用（纯训练）；无 resume。
- 每个样本 batch 预热 2 次、计时 3 次。一次测量仅一个 forward/backward/optimizer，默认无累积。
- 脚本：`scripts/debug_transfusion_step.py`。NPU synchronize 分段计时记录 CPU DSP、传输、S3、
  Whisper、NTP、FM forward、backward、clip 和 optimizer；嵌套时间不可重复相加。
- 输出根：`runs/transfusion_debug_noaccum_20261008/`。无 checkpoint 和推理音频输出。

| 容器 | 本地卡 | 数据 | 单次 batch | 输出 |
| --- | --- | --- | --- | --- |
| `8e12cfe2f4fb` | 0 | 真实动态 sampler 首份 90 条、约 9 秒/条，在线退化 | 2,8,11,24,45,90 | `variable/` |
| `532b0b1b73ff` | 1 | 真实训练语音等长 10 秒 fixture | 2,8,24,45,80 | `equal10/` |

## 已完成结果

稳定值取 2 次预热后的 3 次测量中位数；计时包含频谱前端、编码器、
两支模型前后向、裁梯度和 Adam 更新，不包含预先取好的文件解码/在线退化等待。
这不是 4 卡端到端耗时，且阶段内 synchronize 会影响执行重叠。

| 数据 | 单卡条数 | 音频秒/update | 秒/update | 峰值 allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| 真实变长约 9 秒 | 2 | 17.776 | 1.122 | 16.60 |
| 同上 | 8 | 71.325 | 2.186 | 19.08 |
| 同上 | 11 | 97.974 | 2.811 | 20.65 |
| 同上 | 24 | 213.918 | 5.745 | 27.66 |
| 同上 | 45 | 400.957 | 10.342 | 38.88 |
| 等长 10 秒 | 2 | 20 | 1.063 | 16.60 |
| 同上 | 8 | 80 | 2.137 | 19.45 |
| 同上 | 24 | 240 | 6.119 | 29.02 |
| 同上 | 45 | 450 | 11.469 | 41.54 |

真实 90 条 / 802.086 秒（接近 76800 帧）和 10 秒 × 80 条均在 backward OOM。
原异常分别为 `RuntimeError: NPU out of memory. Tried to allocate 890.00 MiB`
与 `880.00 MiB`；设备可用容量 60.96 GiB，allocated 50.56 / 50.26 GiB，
reserved 59.28 / 59.64 GiB。未经 allocator 专项对照，不能排除显存碎片影响，
也不能宣称所有优化后都绝不可能容纳 76800 帧。
初版诊断脚本误引用不存在的 `torch.npu.OutOfMemoryError`，随后额外抛 AttributeError；
已改为只匹配 NPU OOM 的 RuntimeError，其他错误原样抛出。原始计时均已保存到 JSONL；
两原容器 exit 1，因上述异常未生成最后的 summary.json。

45 条真实变长的均值分解：前端 1.801 秒、Whisper 条件 0.558 秒、NTP 0.529 秒、
FM forward 1.322 秒、backward 5.962 秒、clip+Adam 0.162 秒。
Whisper 变长分组有额外开销，但此例耗时最大部分为反向传播。
同样 10 秒 × 8 条仍约 2.14 秒，历史 1.793 秒测量为更早模型/训练方式，
不能把约 1600 秒音频/卡/更新的正式 57 秒直接与 80 秒音频的小 batch 比较。
本轮没有完成等数据量的拆分/不拆分对照，因此不量化额外微批拆分的净开销。

用户随后明确改为最长 10 秒、减小实际 batch 并补训练步数，
因此后续验证采用新配方，不再继续微批策略调优。
新训练已移除额外拆分，见[10 秒直接组批记录](TRANSFUSION_10S_DIRECT_BATCH_20261008.md)。
原正式任务与预算见[帧训练记录](TRANSFUSION_FRAME_TRAINING_20261008.md)。
