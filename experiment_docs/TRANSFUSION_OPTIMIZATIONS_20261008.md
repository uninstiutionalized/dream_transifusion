# Transfusion attention and DDP 优化（2026-10-08）

本次改动只针对 Transfusion 的计算图和分布式梯度存储，没有启动或修改正式 CFM/Transfusion 训练任务。

## 实现

- `enhance_transfusion/layers.py` 新增 TND 变长 attention。每个 batch 行按照有效 mask 打包，使用 `actual_seq_qlen/actual_seq_kvlen` 传给 CANN `npu_fusion_attention`；语义支路使用独立的 causal segment，声学支路使用独立的 query/key segment。padding 和 CFG 丢弃的语义 key 不进入 attention，RoPE 仍在打包前按原始绝对位置计算。
- 昇腾路径保留原生 GQA（Q 16 heads、K/V 8 heads），不再 `repeat_interleave` K/V。无法使用融合算子的 CPU/旧路径仍保留显式 GQA fallback。
- Q/K 的 RMSNorm 继续使用 `npu_rms_norm`，RoPE 改用 `npu_rotary_mul`；split-half 的 Qwen3 旋转公式和旧实现一致。`TRANSFUSION_NPU_FUSED_ROPE=0` 可关闭 RoPE fused kernel。
- 当前 batch 没有 padding 或 CFG key drop 时跳过 TND 打包；CPU 保留 dense reference 路径，便于 checkpoint 和数值回归。`model.varlen_attention: false` 或 `TRANSFUSION_VARLEN_ATTENTION=0` 可关闭变长路径。
- 多卡 Accelerate DDP 默认设置 `gradient_as_bucket_view=True`，使第一次归约后参数梯度直接视作通信 bucket 的 view，减少一份完整 FP32 梯度存储。可通过 `runtime.gradient_as_bucket_view: false` 回退。

## 验证

昇腾 910B4/CANN 8.2 的独立算子短测结果：

| 测试 | 结果 |
| --- | --- |
| TND 变长 attention 前后向 | 通过；输出和 Q/K/V 梯度均有限 |
| causal packed vs dense（有效 query） | 最大绝对误差 0（BF16，同一 CANN kernel 对照） |
| CFG 行级 key drop packed vs dense（有效 query） | 最大绝对误差 0 |
| fused RoPE vs split-half reference | 最大绝对误差 0 |
| Transfusion tiny NPU forward/backward | 通过，semantic FM 梯度存在 |
| Python 回归测试 | 原优化路径 `74 passed`；临时密度门控版本 `75 passed`，该门控已撤回 |

随后针对用户反馈又在同一台 `szaic-mlops-npu-0003` 的 910B4 上做了三路局部
前后向对照（VC job `job-179146799388521430736-chenguanyu`，结果见
`runs/transfusion_flash_audit_20261008/sweep/`）。旧的局部脚本默认生产函数已经是
native GQA，容易把“当前路径”和“显式复制 K/V 的旧路径”混在一起；新脚本明确测量了
`dense_expanded_gqa`、`dense_native_gqa` 和生产布局的 `tnd_varlen_native_gqa`。

采用声学形状 `B=40, Q=1874, K=2875` 和人工生成的长度分布，均为 BF16 单次 forward/backward：

| 有效 token 密度 | 显式复制 GQA | dense native GQA | TND varlen native GQA |
| ---: | ---: | ---: | ---: |
| 约 0.71 | 84.0 ms | 73.1 ms | **56.9 ms** |
| 约 0.79 | 83.5 ms | **62.3 ms** | 70.5 ms |
| 约 0.84 | 84.1 ms | **65.4 ms** | 76.8 ms |
| 约 0.87 | 83.3 ms | **73.0 ms** | 83.3 ms |

三路有效 query 输出的最大绝对误差为 `4.9e-4`（BF16）。此脚本的 TND 计时包含 gather/scatter，
不能将差异全部归因于 CANN 内核；dense 的无效 query 上游梯度没有置零，没有做同目标梯度误差对照。
脚本也没有在各路径之间重置显存峰值，且保留了参考张量，其显存数字不能用于比较路径收益。
这些局部数据只说明实现性能受形状/打包影响，不能据此为语义、声学两支制定统一密度门限，
也不能判定 A800 与昇腾的差异仅来自硬件。A800 分支源码对照见
[A800 实现审阅](TRANSFUSION_A800_COMPARISON_20261008.md)。

使用真实 0.6B、40 条×10 秒、单 NPU、BF16、单次前后向的最终稳态对照。两组使用同一份数据和模型，只通过环境变量关闭 TND packed 路径：

| 路径 | 稳态平均 | 峰值 allocated |
| --- | ---: | ---: |
| dense（TND 关闭，sequence-first + native GQA + fused RoPE） | 9.478 s/step | 37.557 GiB |
| TND varlen（sequence-first + native GQA + fused RoPE） | 9.049 s/step | 36.355 GiB |

这两次记录相差约 4.5% 和 1.2 GiB allocated；都取 sampler 首批 40×10 秒录音，
不能将其描述为不同的音频长度分布，也没有保存足够的逐步 attention 路由记录来归因。
此后增加了全有效 mask 时跳过 TND 的判断，9.049 秒不能当作该判断加入后的实测。
此前 11 秒左右的测量还没有全部采用 sequence-first、原生 GQA 和 fused RoPE。

昇腾算子对照覆盖了含中间 padding 的 causal sequence 和行级 CFG key drop；已测样例没有发现数值错误。
这不能排除后端选择、打包反向和内存布局上的性能问题。

曾试验统一 75% 密度门控，后已撤回，当前没有 `TRANSFUSION_VARLEN_MAX_DENSITY` 开关。
该版本整步 9.240 秒，但前端为 1.689 秒、forward/backward 合计 7.398 秒；此前 TND 记录为
前端 1.887 秒、forward/backward 合计 6.997 秒，不能将前端波动当作 attention 提速。
目前恢复为有无 padding/CFG mask 的原选择逻辑；全有效语义 mask 会走 dense，是后续需要单独验证的差异。
密度试验完整模型 job `job-179146871907784224579-chenguanyu`（Completed），原配置
`configs/transfusion/qwen3_06b_prefix_10s_stage1.yaml`、Qwen3-0.6B-Base 初始化、1 NPU、B40、
2 次预热+3 次测量、无累积、无 checkpoint；LR 5e-5/1e-4、warmup 2000/2000、cond_drop 0.2、
pred 0、CFG 不适用。产物 `runs/transfusion_flash_audit_20261008/adaptive_full/summary.json`。

## 运行参数

默认配置已开启：`model.varlen_attention: true`、`runtime.gradient_as_bucket_view: true`。本次没有改变学习率、warmup、条件丢弃概率、batch、训练步数或 checkpoint。
