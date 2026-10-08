# Transfusion A800 优化验证（2026-10-08）

两张 A800-SXM4-80GB，PyTorch 2.8.0+cu128、FlashAttention 2.8.3、Triton 3.4.0。
双 Qwen3-0.6B Transformer 全参训练，893,208,196 个可训练参数，bf16、gradient checkpointing。
真实 Whisper/S3/Mel 前端、真实 Emilia/MLS 录音，保留 noisy Mel 时间前缀及 token-only CFG drop 0.2。
没有减少训练工作量：每卡帧预算 38,400，梯度累计 1。

## 固定同一批录音

每卡 40 条×10 秒；各实现预热 2 步，再计时 5 步，每步取两 rank 较慢者。
计时包含前端、前后向、重计算、NCCL、梯度裁剪及 AdamW；不含模型加载、重复取数/退化、保存。

| 实现 | 平均秒/步 | 单卡峰值 allocated |
| --- | ---: | ---: |
| SDPA + eager | 9.43184 | 39.742 GiB |
| FlashAttention + eager | 7.00079 | 39.825 GiB |
| FlashAttention + Triton RMSNorm/RoPE | **4.84499** | **37.958 GiB** |
| SDPA + eager 末尾复测 | 9.51115 | 39.741 GiB |

全优化耗时减少 48.6%，吞吐 1.947 倍，首尾基线差异 0.84%。
allocated 减少约 1.78 GiB；reserved 为 51.05→54.80 GiB，不能当作设备总占用同幅下降。
所有组启用 DDP gradient_as_bucket_view，没有单独测其收益。
kernel profiler 确认 FlashAttention varlen/Triton 内核执行；反向（含重计算/NCCL）约 6.81→3.10 秒。

## 正式入口动态 batch

分别从相同初始化/seed 运行 8 步，排除前两步，含真实数据等待与在线退化。
前六步每卡约 40 条×10 秒，后两步 53/57 条较短录音。

| 指标 | SDPA + eager | 全部优化 |
| --- | ---: | ---: |
| 平均秒/步 | 9.14883 | **4.78561** |
| 等待数据 | 28.9 ms | 29.4 ms |
| 两卡音频秒/墙钟秒 | 87.57 | 167.41 |
| 单卡峰值 allocated | 40.046 GiB | 38.240 GiB |

两边每步样本数、音频秒、有效帧一致；前两步记录的路径与抽样种子一致。
耗时减少 47.7%，吞吐 1.912 倍；无 OOM，loss/梯度有限。短跑不代表 Stage 2 hard 退化或长期均值。

## 正确性与恢复

- 88 项 CPU 回归通过，最终版本 10 项 CUDA 数值和信息边界测试通过。
- 优化路径使用小型 Qwen 兼容分支、真实冻结 Whisper/S3 和录音做双卡恢复验证：
  第 1 步保存后新进程恢复到第 2 步，与连续两步的 256 个权重/Adam/RNG 张量逐 bit 一致，最大误差 0；
  调度、数据游标、抽样路径和种子也一致。
- 完整模型短跑没有写多 GB checkpoint；没有把小模型恢复结果当作全尺寸长期恢复保证。
- 所有测试结束后退出并释放 GPU 6、7；没有启动正式长训练。

复现命令、可选 fast 配置和环境安装见 [工程优化文档](../TRANSFUSION_OPTIMIZATION.md)。
本机原始日志、逐步 JSONL、算子表、源码 SHA256 及恢复对比保存在
`outputs/transfusion_fast_validation_20261008_203531/`，训练输出不随代码上传。
