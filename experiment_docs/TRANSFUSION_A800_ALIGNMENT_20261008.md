# A800 fast 路径的 Ascend 对齐与实测

参考分支为 `a800@ead5fdd1b0d18b34fa6379bc2b5ec189fbfa6452`，
源码审阅见 [A800 对照](TRANSFUSION_A800_COMPARISON_20261008.md)。
本次实现 NPU 等价路径；CUDA FlashAttention/Triton 内核本身不能在 Ascend 上执行。
没有重启正式 Transfusion 长训，也没有修改正在运行的 CFM 任务。

## 实现范围

- `model.a800_fast_path=true`：全有效语义序列也使用 causal TND FlashAttention，
  不再因没有 padding 而切回 dense mask；语义、声学的 packing plan 每支路构建一次。
- NPU 的 gather/pad 使用显式 autograd，利用索引唯一性在反向做 scatter，避免通用重复索引归约。
- RMSNorm 在连续末维上调用 CANN 融合算子；RoPE 反向只求输入梯度，
  保存固定 cos/sin，不保存输入，也不计算 dcos/dsin。保留原生 GQA 和 sequence-first 布局。
- `data.spectral_device=npu`：24→16 kHz sinc 重采样、BigVGAN Mel、Whisper/S3 log-Mel 在 NPU FP32 计算。
  用实数 STFT 表示避开 complex abs；各前端滤组、epsilon、padding、帧数及逐条 max 归一化保持原定义。
  重采样以相同滤波系数的 FP32 矩阵乘法实现，避免 CANN convolution 的 HF32 首次调用缓存影响数值。
- DDP 继续使用 `gradient_as_bucket_view=True`。
- 保留 noisy Mel 前缀、只在 flow 段计算 FM loss、FM→语义梯度、GT/CFG 模式及全部参数名字。
  旧配置默认走原路径，新配置单独登记。没有减少 batch、裁短到 10 秒以下或切断梯度。
- 对齐 A800 的 `train --benchmark`：仅允许 fresh、1..100 update 的有界诊断，跳过 checkpoint 保存，
  仍使用正式 dataloader、loss、优化器与日志流程。

配置：
[Stage 1](../configs/transfusion/qwen3_06b_prefix_10s_fast_stage1.yaml)、
[Stage 2](../configs/transfusion/qwen3_06b_prefix_10s_fast_stage2.yaml)。
训练预算继承当前 10 秒版：Stage 1 100,000、Stage 2 新增 200,000 updates；
8 卡累积 1 次、4 卡累积 2 次，reference global frame cap 均为 307,200。
这是配置预算，本次没有执行正式训练。

## 环境、输入与计时口径

- 本地节点：`szaic-hpc-debug-0003`，Ascend 910B4-1，CANN 8.2.RC1，torch/torch_npu 2.6。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 单卡容器：`8d1813c4708f`；四卡容器：`54def35ca422`。本地 Docker 诊断，无 VC parent job ID。
- 数据：Emilia+MLS，DNSMOS OVRL>3.40、clean 0.5..30 秒，语言权重 7:2:1；
  `configs/data/emilia_mls_ovrl340_duration_lang721.yaml` 与 `v2_stage1_balanced.yaml`。
  取 reference-world=8 的首批真实录音，裁剪后每卡 40×10 秒、38,400 帧上限。
- 初始化：`/aistor/sjtu/hpc_stor01/home/chenguanyu/llm/Qwen3-0.6B-Base`，双支全参，BF16、梯度重算。
  LR 峰值为语义 5e-5、声学 1e-4，warmup 均为 2,000；cond_drop=0.2、pred=0；CFG 不适用。
- 固定批对照每组 2 步预热、5 步计时，诊断每卡累积 1 次。包含前端、前后向、AdamW，
  多卡包含梯度通信；不含重复文件读取/在线退化及 checkpoint 保存。
  分阶段计时显式同步，因此以正式入口的整步 wall time 另行检查实际训练速度。
- 与 A800 对照脚本一样，同一模型和优化器连续运行各组，每组重置随机种子以匹配 CFG/t/noise；
  权重不回滚，各组 loss 不能当作相同权重下的数值对照，数值/梯度正确性由独立测试覆盖。
- 输出根目录：`runs/transfusion_a800_alignment_20261008/`，输入路径/哈希见各目录的 `input_rank*.json`，
  逐步指标见 `steps_rank*.jsonl`，汇总见 `summary_rank*.json`，运行参数和源码校验值也保存在目录内。
  首次 `single/` 因诊断脚本误改 sampler reference world 未获得 B40 首批，尚未执行模型训练；
  修正诊断取样后使用新的 `single_v2/`，保留失败记录。

## 单 NPU 固定批对照

结果：`runs/transfusion_a800_alignment_20261008/single_v2/summary_rank0.json`。

| 路径 | 前端（含 S3）s | 前向 s | 反向（含重算）s | 整步 s | peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 当前基线 | 1.8043 | 1.9157 | 5.5059 | 9.3825 | 36.386 |
| 仅模型算子对齐 | 1.9162 | 1.8474 | 5.3958 | 9.3181 | 35.926 |
| 模型算子＋NPU 前端 | 0.1791 | 1.8473 | 5.3920 | 7.5794 | 35.925 |
| 当前基线末尾复测 | 1.7763 | 1.9153 | 5.5061 | 9.3611 | 36.392 |

整步耗时下降约 19.2%，吞吐约为原来的 1.24 倍；前后基线相差 0.23%。
模型前后向本身只减少约 0.18 秒（2.4%），主要收益来自 NPU 前端。
peak reserved 约 45.70 GiB，无 OOM。不能把该结果说成复现了 A800 的 4.845 秒整步。
原 Ascend 基线已有融合 attention/RMSNorm，这与 A800 的 memory-efficient SDPA/eager 基线不同。

## 正确性验证

`regression.log`：91 passed（32.93 秒），包括全有效 causal TND 调用与未来 token 隔离、
CFG 中间空洞、长于 2048 的 causal attention、Q/K/V 梯度、noisy Mel 开关、
checkpoint 重算下 FM→语义梯度、FP32 前端与 CPU 定义对照、不同长度与低音量输入、
旧配置默认值及两阶段续训、benchmark 参数边界。
单卡四组实际参数/梯度设备审计均通过，详见 `single_v2/devices_*_rank0.json`。

## 四卡与正式入口短测

固定 B40×10 秒、无累积的四卡结果保存在
`runs/transfusion_a800_alignment_20261008/four_v2/summary_rank*.json`；
以每个 update 的最慢 rank 计时：

| 路径 | 整步 s | peak allocated GiB | peak reserved GiB |
| --- | ---: | ---: | ---: |
| 当前基线 | 10.001 | 38.097 | 46.861 |
| 模型算子＋NPU 前端 | 7.677 | 37.633 | 46.861 |
| 当前基线末尾复测 | 9.636 | 38.101 | 46.861 |

四卡 fast 路径较基线约快 23.2%。算子 trace 位于
`four_v2/trace_rank0/`；热点仍是 CANN FlashAttention 前后向和 MatMul，
而非 CPU 等待。四卡每个 rank 的 635 个参数梯度都是 bucket view。

正式动态组批入口短测：容器 `54def35ca422`，本地节点
`szaic-hpc-debug-0003`，4 NPU，fast Stage 1，`--benchmark --stop-after-updates 2`，
输出 `runs/transfusion_a800_alignment_20261008/formal_v1/`。
运行时显示 `accumulation=2`、每卡 38,400 帧、global cap 307,200、最长 10 秒，
两次 update 都执行两个原始 batch 的前后向，没有内部微批拆分；
`scripts/verify_transfusion_frame_run.py` 返回 `status=ok`。
首个 update 包含编译和数据准备，最慢 rank 45.90 秒；稳定的第二个 update 为
17.21 秒，peak allocated 40.05 GiB、reserved 48.72 GiB，无 OOM。
4 个 rank 的 condition、semantic、acoustic、S3 和投影输入均在对应 NPU，
FM/semantic 梯度均为有限值；TensorBoard 与 W&B 均为本地离线记录。

## 前端离散标签差异

连续前端在真实 B40 对照中通过：Whisper Mel 最大绝对误差
`4.09e-5`，clean Mel `1.86e-3`，noisy Mel `3.10e-3`，均在测试容差内。
CPU 与 NPU S3 Mel 的微小差异会在离散量化边界放大：20,000 个有效标签中有
228 个不同（1.14%）。重复 CPU→CPU 和 NPU→NPU 结果完全稳定；即使在 FP32
量化器中仍有 1 个标签不同。该现象不是随机性或梯度 detach。
这是 2026-10-08 历史配置的记录。当前统一后的 Native CFM/Transfusion 配置默认
`spectral_device=npu`；CPU 频谱路径只作为显式 parity/debug 参考保留。旧配置仍可
复现实验当时的 CPU S3 标签，不能把它的设备结论套用到当前主线。
若实验要求标签逐个完全一致，应使用 CPU 前端或单独缓存 CPU S3 codes，不能把 NPU
前端称为 bit-exact 替代。
