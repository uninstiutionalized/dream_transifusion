# Transfusion A800 工程优化与复测

2026-10-08：已在空闲的 GPU 6、7 上完成真实全尺寸模型双卡测速。
固定每卡 40 条×10 秒时，SDPA/eager **9.432 秒/步**，FlashAttention+融合算子 **4.845 秒/步**；
正式入口的动态 batch 短跑为 **9.149→4.786 秒/步**。两项均为梯度累计 1，单步耗时约减半。
仍通过独立配置启用；当前没有启动正式长训练。
仓库内可共享的测试摘要见 [双卡测速记录](benchmarks/transfusion_a800_20261008.md)；
下文提到的 `outputs/` 路径是本机原始产物，不包含在 Git 仓库中。

## 已实现的优化

| 改动 | 实现 | 保持的训练语义 |
| --- | --- | --- |
| 变长 FlashAttention 2 | `fast_ops.PackedAttention` 把有效 Q/K/V 打包，直接使用 GQA；每个支路只构建一次索引，在各层及梯度检查点重计算时复用 | 语义因果顺序、padding、token-only CFG、声学全局注意力、FM→语义 K/V 的梯度 |
| 融合 RMSNorm | Triton 前向、输入梯度、权重梯度；FP32 归一化统计，保留 BF16 运算边界 | epsilon、归一化维度、可训练 FP32 权重 |
| 融合 RoPE | Triton split-half 旋转及其反向，RoPE 因子仍由原代码计算 | 原位置编号、Qwen 的 split-half 约定、CFG 不改变位置 |
| Q/K 内存布局 | 在连续的 `[B,T,H,D]` 上做 head-wise norm，再转为 attention 布局 | 仍只沿 head_dim 归一化 |
| DDP 梯度缓冲区复用 | 训练入口与 profiling 均设置 `gradient_as_bucket_view=True` | 参数、梯度 all-reduce、优化器和梯度累计规则 |

不是去掉 noisy Mel、截短音频、缩小 batch 或关闭条件：这些模型/训练配置没有因优化改变。
语义 mask 中的 Whisper padding 可能位于序列中间，不能只按总长度裁尾；本实现保留有效位置原顺序，
对 causal self-attention 同时压紧 Q/K。声学按自己的有效 query mask 和独立的 CFG key mask 打包。
无效 query 的 attention 输出填零，这些位置不参与有效 loss，也不再作为后续层的可见 K/V。

逐 token 的 AR KV-cache 路径继续用原 SDPA，避免 FlashAttention 非方阵 causal 对齐约定改变解码逻辑。
prefill、训练语义支路与 flow 声学支路可走 FlashAttention。CPU/FP32 attention 继续走 SDPA。
融合算子是局部 Triton kernel，不使用整模型 `torch.compile`；batch/序列长度为运行时参数，
固定 head/hidden 维度会生成少量内核变体，不随每种音频长度创建一份 Dynamo 计算图。

DDP 复用通信 bucket 主要用于节省显存。约 893M 个 FP32 梯度理论上对应 3.33 GiB，
实际节省量与首步 bucket 建立、分配器和计算图有关。本次所有实现都启用 bucket 复用，
因此下表反映 attention/融合算子的额外收益，没有单独测量 bucket 复用的速度收益。

## 配置与依赖

开关彼此独立：

```yaml
model:
  attention_backend: flash  # sdpa / flash
  fused_kernels: true       # RMSNorm + RoPE
```

默认值仍为 `sdpa` / `false`，旧配置保持原路径。提供三份可直接使用的新配置：

- `configs/transfusion/qwen3_06b_prefix_10s_fast_stage1.yaml`
- `configs/transfusion/qwen3_06b_prefix_10s_fast_stage2.yaml`
- `configs/transfusion/qwen3_06b_prefix_10s_fast_benchmark.yaml`

Stage 1/2 仅覆盖 kernel 开关及独立输出目录，仍沿用原有训练量、学习率、数据、退化和 8-rank 批量定义。
benchmark 配置额外把 `reference_world_size` 改为 2、关闭 W&B，**两卡时每卡一批、梯度累计 1**。
帧预算仍为每卡 38,400，10 秒录音时通常每卡 40 条。不要直接用正式 Stage 配置测试“两卡无累计”，
因为正式配置在两卡上会累积 4 批。

本机已安装并验证导入的环境：Python 3.10、PyTorch 2.8.0+cu128、CXX11 ABI=True、
FlashAttention 2.8.3、PyTorch 自带 Triton。`pip check` 通过。

```bash
conda activate /aistor/hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-train
export PYTHONNOUSERSITE=1
# 仅对应以上 Python / torch / CUDA / ABI 组合；本机已经安装，无需重复。
python -m pip install --no-deps \
  'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl'
```

FlashAttention 是可选依赖，未硬塞进通用 requirements 安装流程，避免不同机器误装不兼容 wheel。
选择 `flash` 而没有可用扩展时会明确报错；不会悄悄回退后仍声称在测 FlashAttention。

## 已完成验证与当前证据

- 最终 88 项 CPU 测试通过（10 项 GPU 测试在该次运行中跳过），包括直接对参考实现的 loss/全部参数梯度对比、
  阶段切换、旧 checkpoint 缺少 kernel 字段时的兼容性、数据加载与采样恢复。
- 10 项 CUDA 测试通过：FlashAttention 输出和 Q/K/V 梯度、内部 padding 空洞、混合 CFG、
  RMSNorm/RoPE 前后向、带 gradient checkpointing 的联合损失/全部参数梯度、真实 AR 条件模式、
  CFG 与因果信息隔离、原有 CUDA cached generation。
- BF16 下比较数值容差，不保证与旧 kernel 逐 bit 一致。不同后端的归约顺序会改变舍入；
  切换 kernel 后的训练轨迹不能声称与未切换运行完全一致。
- Triton 的 batch/长度改为运行时参数后，16 个 BF16/FP32、正反向/广播内核变体通过离线编译；
  最终版本的上述 10 项 CUDA 测试也已重新通过（53.59 秒）。
- 完整 893M 模型在双 A800 上完成固定批次各实现对照，以及原版/优化版各 8 步正式入口训练，
  前后向、优化器、loss/梯度和动态 batch 均正常，无 OOM。
- 优化路径另完成正式训练入口的双卡保存/恢复验证：小型 Qwen 兼容支路、真实冻结 Whisper/S3、
  真实录音，每卡 1 条×1 秒、梯度累计 1。在第 1 步 checkpoint 启动新进程恢复至第 2 步，
  与连续两步运行的 256 个权重/Adam/RNG 张量完全一致，最大误差 0；调度、数据游标、路径和种子也一致。
  此项验证的是恢复机制，不是全尺寸模型长期恢复的逐 bit 保证。

## 完整双卡测速结果

GPU 6、7 启动时显存占用为 0。固定批次用同一组真实录音，每卡 40 条×10 秒，梯度累计 1，
每项预热 2 步后计时 5 步，每步取两个 rank 较慢者。含真实 Whisper/S3/Mel 前端、前后向、
梯度检查点重计算、NCCL 和 AdamW；重复使用已加载录音，不含重复取数/在线退化。

| 实现 | 秒/步 | 单卡峰值 allocated |
| --- | ---: | ---: |
| SDPA + eager | 9.432 | 39.742 GiB |
| FlashAttention + eager | 7.001 | 39.825 GiB |
| FlashAttention + 融合 RMSNorm/RoPE | **4.845** | **37.958 GiB** |
| SDPA + eager 末尾复测 | 9.511 | 39.741 GiB |

全优化相对首次基线吞吐 **1.947 倍**，耗时减少 **48.6%**；首尾基线差异 **0.84%**。
仅 FlashAttention 降低约 25.8% 耗时，在此基础上融合算子再降低约 30.8%。
峰值 allocated 减少约 1.78 GiB；reserved 则为 51.05→54.80 GiB，受缓存/分配形态影响，
不能把 allocated 的下降直接等同于 nvidia-smi 显存减少相同数值。

| 分段（两 rank 均值） | SDPA + eager | 全部优化 |
| --- | ---: | ---: |
| S3/Mel/音频传输前端 | 0.423 秒 | 0.444 秒 |
| 条件/语义/声学全部前向 | 2.166 秒 | 1.269 秒 |
| 反向，含重计算和通信 | 6.811 秒 | 3.102 秒 |
| 梯度裁剪和优化器 | 0.030 秒 | 0.029 秒 |

算子 profiler 确认使用 FlashAttention varlen 和 Triton 内核：attention 前向+反向 CUDA self time
约 4.047→1.392 秒，`aten::copy_` 约 0.805→0.164 秒。算子表有嵌套记录，不能把所有行求和。

另从相同初始化/随机种子分别启动正式训练入口，各运行 8 步，排除前两步：

| 正式入口，含真实取数和在线退化等待 | SDPA + eager | 全部优化 |
| --- | ---: | ---: |
| 平均秒/步 | 9.149 | **4.786** |
| 等待数据 | 28.9 ms | 29.4 ms |
| 两卡音频秒/墙钟秒 | 87.57 | 167.41 |
| 单卡峰值 allocated | 40.046 GiB | 38.240 GiB |

动态 batch 前六步每卡约 40 条×10 秒，后两步 53/57 条、更短录音。
两边每一步的样本数、有效 Mel 帧、音频秒完全一致，前两步记录的路径和抽样种子一致；均每步只做一次前后向。
耗时减少 **47.7%**，吞吐 **1.912 倍**。这是短跑结果，不代表长期运行或 Stage 2 hard 退化的稳定均值。
两项测速仍保留 noisy Mel prefix、原训练目标、原每卡帧预算，没有靠减少工作量获得提速。

原始配置、代码 SHA256、逐步结果、算子表与运行状态位于
`outputs/transfusion_fast_validation_20261008_203531/`，汇总为 `summary.json`。
完整模型测速不保存多 GB checkpoint；单独的恢复验证使用小 Qwen 兼容支路与真实 Whisper/S3/数据。
所有短跑正常退出，结束后 GPU 6、7 的显存占用均为 0 MiB。

## 算子级测速（不是整步训练时间）

在 GPU 6 上使用当前训练的真实张量尺寸，每项前向+反向预热 2 次，计时 5 次，前后各跑一次基线。
GPU 上有其他训练进程，特别是声学 attention 的基线发生明显波动，结果只作方向判断。

| 算子 | 原实现首次均值 | 优化实现均值 | 原实现复测均值 |
| --- | ---: | ---: | ---: |
| 语义 attention，B40 / Q=K1001 | 39.95 ms | 16.88 ms | 40.14 ms |
| 声学 attention，B40 / Q1874 / K2875 | 169.74 ms | 76.13 ms | 223.59 ms |
| head RMSNorm，B40 / T1874 / H16 / D128 | 30.77 ms | 4.26 ms | 30.72 ms |
| hidden RMSNorm，B40 / T1874 / D1024 | 16.72 ms | 2.99 ms | 16.53 ms |
| RoPE，B40 / T1874 / H16 / D128 | 16.81 ms | 3.32 ms | 16.79 ms |

语义 attention 约 2.37 倍，两个 RMSNorm 约 5.6–7.2 倍，RoPE 约 5.1 倍。
这些是单个算子的局部收益，不能直接乘到此前 9.39 秒/步，也不能将各项相加来估算整步收益。
算子基准预先生成 packing 索引；完整模型 profiling 会包括建索引、前端、重计算和通信。
FlashAttention 的此版 packing/反向临时缓冲使 attention 算子峰值 allocated 比原版更高：
语义 1.80→2.22 GiB、声学 3.94→4.76 GiB，不能单凭少了 GQA repeat 就推断整模型显存一定下降。

原始结果：`outputs/transfusion_kernel_optimization_20261008/microbench.{json,log}`。
通过的 GPU 测试日志：`outputs/transfusion_profile_20261008/fast_ops_tests_gpu6.log`。
离线编译日志：`outputs/transfusion_kernel_optimization_20261008/offline_compile.log`。
最终 CPU 回归：`outputs/transfusion_kernel_optimization_20261008/cpu_tests.log`。

## 复现命令

在仓库根目录、上面的 conda 环境中运行。先确认 6/7 卡有足够显存，最好没有其他计算任务。
每次 profiling 使用新输出目录，避免混合不同实验记录。

### 1. 最终 CUDA 数值回归

```bash
CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 python -m pytest -q \
  tests/test_transfusion_fast_ops.py tests/test_transfusion_cuda.py
```

### 2. 完整两卡、固定同一批录音的实现对照

```bash
CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=4 \
  python -m torch.distributed.run --standalone --nnodes 1 --nproc_per_node 2 \
  scripts/profile_transfusion_a800.py \
  --config configs/transfusion/qwen3_06b_prefix_10s_fast_benchmark.yaml \
  --output-dir outputs/transfusion_fast_compare_01 \
  --compare-kernels --case-batch 40 --warmup 2 --iterations 5 --operators
```

依次执行 SDPA+eager、Flash+eager、Flash+fused、SDPA+eager 复测。
每项都是真实全尺寸模型、每卡 40 条×10 秒、一次 forward/backward/AdamW 更新；梯度累计 1。
每项重置随机种子，使对应步骤采用相同的 time/noise/CFG 抽样；模型权重/Adam 则持续更新，
所以 loss 不能用来做严格数值比较（数值等价由测试检查）。学习率仍处于原 2,000 步 warmup。
各项均保留 noisy Mel prefix 和相同训练语义。

分段同步计时包括真实前端、前后向、NCCL 和优化器，不包含重复磁盘读取/退化；
该对照关闭 DataLoader 后复用同一批实际录音。额外 profiler 单步不纳入速度均值。
输出 `phases_rank*.jsonl`、`summary_rank*.json`、两个后端的 `operators_*_rank*.{json,txt}`。
`total` 每步取两个 rank 较慢者再求均值；嵌套阶段不能重复相加。
如果前后 SDPA 基线差异大，先排查共享 GPU 干扰，不能直接公布速度倍数。

### 3. 正式入口、动态 batch 的 8 步短跑

```bash
CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=4 \
  python -m torch.distributed.run --standalone --nnodes 1 --nproc_per_node 2 \
  -m enhance_transfusion.train \
  --config configs/transfusion/qwen3_06b_prefix_10s_fast_benchmark.yaml \
  --output-dir outputs/transfusion_fast_dynamic_01/run \
  --benchmark --stop-after-updates 8
```

保留真实数据加载/在线退化，每次更新后记录 loss、token accuracy、梯度、耗时、实际帧数/音频秒和显存。
不写 checkpoint；没有把学习率日程压缩到 8 步。做原版对照时，用一份继承 benchmark 的 YAML 将
`attention_backend` 设为 `sdpa`、`fused_kernels` 设为 `false`，并指定不同输出目录。

### 4. 准备正式两阶段运行（这里只打印，不启动）

```bash
python scripts/train_transfusion_two_stage.py --num-processes 4 \
  --stage1-config configs/transfusion/qwen3_06b_prefix_10s_fast_stage1.yaml \
  --stage2-config configs/transfusion/qwen3_06b_prefix_10s_fast_stage2.yaml \
  --dry-run
```

这使用原有正式有效批量，4 卡累计 2；与以上两卡无累计的测速配置不同。
短跑已确认该优化路径明显提速；开始正式长训练时仍显式选择 fast 配置，便于与旧运行区分。

## 回退与 checkpoint

`model.attention_backend: sdpa`、`model.fused_kernels: false` 即可回到原算子路径。
优化没有增加或重命名模型参数，state_dict 键兼容。训练配置被 checkpoint 保存；
正常 resume 应保留当时 kernel 配置，当前严格配置检查不会默许中途切换实现。
不要手动改已有 checkpoint 的配置来假装是逐 bit 连续恢复。
