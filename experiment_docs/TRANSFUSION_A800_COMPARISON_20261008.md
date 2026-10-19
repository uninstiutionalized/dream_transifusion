# A800 分支实现审阅（2026-10-08）

已从 `git@github.com:uninstiutionalized/dream_transifusion.git` 拉取 `a800`，
固定提交 `ead5fdd1b0d18b34fa6379bc2b5ec189fbfa6452`（Add A800 Transfusion training and optimized CUDA kernels）。
独立 detached worktree：
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-transifusion-a800-review.NjUrFB`。
当前 Ascend 工作目录保持在 `cgy_dev`，此次审阅没有合并 A800 分支、提交远端或启动训练。

## A800 的收益来自哪些改动

以下数字来自分支内的
[完整测速记录](https://github.com/uninstiutionalized/dream_transifusion/blob/ead5fdd1b0d18b34fa6379bc2b5ec189fbfa6452/docs/benchmarks/transfusion_a800_20261008.md)
和 [工程说明](https://github.com/uninstiutionalized/dream_transifusion/blob/ead5fdd1b0d18b34fa6379bc2b5ec189fbfa6452/docs/TRANSFUSION_OPTIMIZATION.md)，
本次没有在 A800 上重新运行。原始 outputs/ 日志不随 Git 上传，当前可核对的是源码、配置、测试和记录。

| 固定录音对照 | 秒/步 | 相对上一项耗时下降 |
| --- | ---: | ---: |
| CUDA memory-efficient SDPA + eager 算子 | 9.43184 | — |
| FlashAttention 2 + eager 算子 | 7.00079 | 25.8% |
| FlashAttention 2 + Triton RMSNorm/RoPE | 4.84499 | 30.8% |
| SDPA + eager 末尾复测 | 9.51115 | 基线波动 0.84% |

两张 A800-SXM4-80GB，torch 2.8/CUDA 12.8、FlashAttention 2.8.3、Triton 3.4；
每卡 40×10 秒、38400 帧上限、无梯度累积，双 Qwen 全参、BF16、checkpoint 重算；
noisy Mel 前缀、FM→语义梯度、cond_drop=0.2、pred=0 都保留。
初始化为 Qwen3-0.6B-Base，Stage 1 峰值 LR 5e-5/1e-4、warmup 各 2000；CFG 不适用于训练测速。
每组 2 次预热+5 次计时，含真实前端、前后向、NCCL 和 AdamW，取两 rank 较慢者；
不含重复取数/退化和 checkpoint 保存。独立正式入口动态 batch 记录为 9.14883→4.78561 秒。
原始产物在 A800 机器 `outputs/transfusion_fast_validation_20261008_203531/`，本机没有这些文件。

## 源码中的关键差异

| 部分 | A800 fast 路径 | 当前 Ascend 路径 / 含义 |
| --- | --- | --- |
| attention 后端 | `flash_attn_varlen_func`，语义 causal=True、声学 causal=False；直接支持 Hq=16/Hkv=8 | `npu_fusion_attention` TND/GQA；旧 Ascend SDPA profiler 已出现 FlashAttentionScore/Grad，因此基线并非 CUDA 的 memory-efficient SDPA |
| 全有效语义序列 | `model.py:176` 只检查 fast 开关、device、dtype、cache，仍用 causal FlashAttention | `model.py:165` 的 `not bool(mask.all())` 将全有效语义序列切回完整三角 mask 的 BNSD 调用，未传 causal sparse_mode；选择策略不一致，收益待实测 |
| packing | `fast_ops.py` 用 flash-attn 的 `index_first_axis` / `pad_input`；索引及 cu_seqlens 每支路构建一次、各层复用 | `SequencePacking` 用通用 `index_select` / `index_copy`，同样每支路复用索引；其反向及布局开销应与纯 TND kernel 分开测 |
| RMSNorm | `cuda_kernels.py` 有 Triton forward、dx、dw，FP32 统计、保留 BF16 舍入边界 | 迁移前的 Ascend 基线已经使用 `npu_rms_norm`，因此 A800 eager→fused 的收益不能直接套用；NPU fused 反向仍需独立 profiling |
| RoPE | Triton split-half forward/backward，反向只保存 cos/sin，布局返回 stride view | `npu_rotary_mul`；算法对齐不代表反向内存/执行时间对齐 |
| Q/K 布局 | 在连续 `[B,T,H,D]` 上做 head norm，再以 view 转置；RoPE 内部回到连续布局 | 当前 Ascend sequence-first 已有相同方向的优化，不能重复计作新增收益 |
| DDP | 所有对照组均 `gradient_as_bucket_view=True` | 已接入；A800 报告的近 2 倍收益没有单独包含此开关的消融收益 |
| 频谱前端 | Mel、Whisper/S3 log-Mel、重采样在 GPU FP32；计时约 0.44 秒 | Transfusion 的必要 DSP 仍在 CPU，历史该段约 1.7–2.0 秒；Whisper/S3 编码器在 NPU，不是整个 encoder 在 CPU |
| optimizer | CUDA fused AdamW | 当前 `AdamW(foreach=False)`；这是额外差异，不是 A800 三组之间的开关 |

A800 的 fast 配置仅覆盖 `attention_backend: flash` 和 `fused_kernels: true`；
benchmark 配置另设 `reference_world_size: 2`，两张卡才是无累积。
融合算子没有替换/新增模型参数，没有用整模型 torch.compile，没有删除 noisy Mel 或切断联合梯度。

## 对 Ascend 排查的结论

可确认 A800 的约 2 倍收益来自 attention 与 RMSNorm/RoPE 两部分共同作用。
目前不能把 Ascend 小幅提速全部归因于硬件，更不能用数值回归通过来排除工程实现的性能问题。
优先单独验证全有效语义序列的 causal TND/BNSD 调度，再拆分包装层 gather/scatter 与纯 TND kernel；
融合 norm/RoPE 需包含反向和 checkpoint 重算计时。前端差距单列，不与 attention 收益混算。

前一轮局部声学微基准无法支持统一 75% 密度门控，该临时改动已撤回；
限制及历史数据修订见 [Ascend 优化记录](TRANSFUSION_OPTIMIZATIONS_20261008.md)。
本次是源码/记录审阅，没有宣称已经在 Ascend 复现 A800 的 4.84 秒整步速度。
