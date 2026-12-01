# GSE baseline：100 ms 增量流式测试

项目根目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`。

本入口与历史离线、10 s 分块和 RT-SEMamba 2 s 分块测试分开。历史脚本、音频和指标保持原路径。
已完成 10 条按时长分位选取的 URGENT2026 音频和合成边界输入验证，见
[验证记录](../experiment_docs/GSE_STREAMING_100MS_20261128.md)。2026-11-29 用户明确授权在本地
0–3 卡运行四组各 1023 条完整推理，见 [全量运行记录](../experiment_docs/GSE_STREAMING_URGENT1023_20261129.md)。

## 模型与资产

| 模型 | 官方来源 | 本地路径（相对项目根） | 运行约定 |
|---|---|---|---|
| Stream.FM SE | https://github.com/sp-uhh/streamfm | `gse_baseline/sources/streamfm`、`gse_baseline/weights/streamfm` | 16 kHz，predictor + 5 步 Euler，sigma_e=0.05 |
| RMFSR | https://arxiv.org/html/2605.16251v1 ，作者演示 https://github.com/sebraun-msr/realtimemeanflowspeechrestoration | `gse_baseline/sources/rmfsr_demo` | 已获取演示网页和音频；未找到官方模型实现/权重，不能运行模型 |
| Real-time RE-USE | https://huggingface.co/nvidia/Real-time_RE-USE | `gse_baseline/realtime_reuse` | 原生 8 kHz，exit_layer=12，lookahead=0，无 BWE |
| RT-SEMamba KD1/KD8 | https://github.com/RoyChao19477/RT-SEMamba | `gse_baseline/rt-semamba` | 16 kHz，分别使用 `g_00766000.pth` / `g_00259000.pth` |

Stream.FM 官方权重来源为 README 中的 [Google Drive 文件夹](https://drive.google.com/drive/folders/1u2QKjGAdxblQVV8-qmifSM9AwhT86LER)。
`python -m gse_baseline.streaming.download_streamfm --output gse_baseline/weights/streamfm` 支持续传，
校验每段 Content-Range、总长度、checkpoint ZIP CRC，并记录 SHA256。下载目录中的 `.part` 不能作为权重使用。
RMFSR 第三方非因果复现权重不视为官方基线，因此没有创建一个虚称可运行的 RMFSR 环境。
本阶段不下载训练集。
Stream.FM 官方示例选取一组 clean/noisy/predictor/4-step 输出，位于 `gse_baseline/sources/streamfm_examples`；
来源 revision 与文件哈希见该目录 `manifest.json`。示例页的 4 步音频不是这里 5 步配置的逐样本参考。

## 环境

新建的独立 Conda 环境（没有 clone 旧环境）：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/streamfm_streaming
/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/semamba_streaming
```

定义见 `gse_baseline/environments/{streamfm_streaming,semamba_streaming}.yml`。
安装必须设置 `PYTHONNOUSERSITE=1`，避免读写共享用户 site-packages。
Ascend 使用本地 CANN 8.2.RC1 Docker、PyTorch 2.6 和 torch_npu 2.6；宿主机 Conda 中的 torch_npu
也需要容器提供 CANN 库。运行入口会清理镜像额外的 PYTHONPATH，再 source CANN 环境。
不需要 CUDA 的 mamba_ssm 扩展；逐帧 Mamba 递推只注入新建模型实例，不改变历史离线路径。

NPU 数值约定：关闭 convolution/matmul HF32。实测 CANN 8.2.RC1/torch_npu 2.6 的
`GELU(approximate="none")` 与 CPU 精确 GELU 不同，实际结果接近 tanh 近似。
新流式 RT-SEMamba 适配器仅对本次模型实例使用 NPU `erf` 公式恢复精确 GELU，保留官方权重；
此差异可能在相位解码及 center=False 的波形起点被放大，不能用裁剪/fade 或放宽容差掩盖。
证据和 CPU/NPU 波形检查见上述验证记录。独立环境还需 CANN 的 attrs/psutil/tornado 等依赖，
环境 YAML 已补齐，并固定 ml-dtypes 0.5.4 以保持 NumPy 1.26.4。

```bash
cd /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
# 在已有本地 Ascend 容器内运行；CPU 验证把 --device 改为 cpu。
bash gse_baseline/streaming/launch_local.sh streamfm \
  --device npu:0 --chunk-ms 100 \
  --manifest gse_baseline/runs/gse_baseline_urgent_streaming_100ms/manifests/urgent10.json \
  --output gse_baseline/runs/gse_baseline_urgent_streaming_100ms/streamfm_npu
```

模型名也可用 `realtime_reuse`、`rt_semamba_kd1`、`rt_semamba_kd8`。一个进程只加载一个模型仓库，
因为上游存在同名的 `models` / `utils` 顶层模块。输出目录非空时拒绝覆盖，未完成结果也保留。
本地卡需空闲或获得共享许可；不启动 VC，不停止已有服务/训练。

## 流式语义与前端

`AudioStream.process(new_audio)` 只接收新增样本；重采样器、STFT 尾部、网络状态和 OLA 缓存跨调用保留。
`reset()` 仅在新音频开始时调用，`flush()` 仅在结束时调用。没有 10 s 重置，没有全前缀重复计算，
没有全句峰值/能量归一化。文件评测器预读 WAV 以模拟网络输入，但模型接口只能访问已送达的包。

| 模型 | FFT / hop | 窗及频谱约定 | 时间状态 |
|---|---|---|---|
| Stream.FM | 512 / 256 | sqrt-Hann，normalized STFT，幅度幂 0.5，去 Nyquist | predictor 一份状态，每个 Euler 时间点独立一份状态 |
| Real-time RE-USE | 320 / 160 | Hann，log1p 幅度，center=True | 官方 StreamingSEMamba + 等价 Mamba.step |
| RT-SEMamba | 400 / 100 | Hann+0.001，配置幅度幂，center=False | 官方 streaming conv/Mamba 缓存 |

center=True 并不预读未来：收到足够样本后才计算相应帧，开头 reflection 在数据到达后构建，结尾 reflection
只在 EOF 执行。重采样使用有状态 soxr HQ，其缓存造成的额外首包延迟计入结果，不把 FFT 窗长当成总延迟。
FFT/复数处理与 OLA 在 CPU；网络实数参数和前向位于所选设备。设备检查记录在 config.json，
是否存在 NPU 算子回退仍需运行日志和数值对照确认。
2026-11-29 按用户要求撤回 DSP 向 NPU 的迁移，恢复此前已完成 CPU/NPU 对照的实现；
Stream.FM 也恢复 CPU 同种子噪声生成。迁移探针仅作为
[历史诊断记录](../experiment_docs/GSE_STREAMING_NPU_DSP_20261129.md) 保留，不用于当前推理。

RT-SEMamba 上游 `StreamingISTFT.finalize()` 会对整段输出的末端回写 fade-out；真正增量输出不能回写已发出的音频。
这里不使用该末端淡出，元数据显式记录 `end_fade=false`。不能据此要求与历史整段保存 WAV 逐样本相同。
center=False 的小窗权重可能放大首尾数值，保留原始浮点波形并记录峰值/潜在 PCM16 饱和比例，不静默裁剪。

## 验证和统计

```bash
python -m gse_baseline.streaming.validate --model streamfm --device cpu --output /绝对路径/streamfm_invariants.json
python -m gse_baseline.streaming.validate --compare /绝对路径/cpu结果 /绝对路径/npu结果 \
  --output /绝对路径/cpu_npu_parity.json
# 无需导入 torch/CANN，汇总当前已完成音频的速度及 CPU/NPU 误差。
python -m gse_baseline.streaming.report_npu \
  gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu0123_20261129
```

检查 DSP 恒等重建、短输入/尾包、20 ms 与 100 ms 分包不变性、重置、未来输入隔离、
Mamba forward/step、官方整段网络/逐帧网络、官方频谱/流式频谱。
phase 用圆周差比较，不能直接用接近零的相位作相对误差。
CPU/NPU 浮点 WAV 比较预设门限：NRMSE≤1e-3、RMSE≤1e-4、max_abs≤1e-2；禁止先 PCM16 裁剪再比较。

推理参数：学习率、训练 warmup、cond_drop_prob、cfg_strength 均不适用；batch=1，FP32。
0.3 s 单独预热后重置全部状态。每包计时包含重采样、频谱、网络、传输和合成，NPU 计时同步设备。
`--paced` 每 100 ms 按时钟送包；默认不等待的运行记录模拟到达时间、积压和首个输出时间。
记录 RTF、P50/P95/P99、100 ms 处理预算超时率、flush 时间、重采样待输出样本、音频长度和峰值。
CPU 结果不能代替 NPU 性能；流式正确也不等于已达到实时（RTF<1）。

每次输出包含 `config.json`（checkpoint/config/manifest 哈希）、逐包 `*.timing.json`、
`progress.json`、`summary.json` 和可导入 W&B 的 `wandb_metrics.json`。
全量本地入口 `gse_baseline.streaming.run_full_local` 在 0、1、2、3 卡分别运行 Stream.FM、
Real-time RE-USE、KD1、KD8，记录独立日志/PID/状态；每组退出后自动核对 1023 条覆盖、
输出采样率、样本数和浮点波形有限性，全部结束后写入 `suite_summary.json`。
文件之间可以通过 `--num-shards N --shard-index I` 并行，每个分片使用独立输出目录 `shardI`。
`python -m gse_baseline.streaming.collect --watch <分片父目录>` 验证配置与文件覆盖后汇总；
未全部完成时仅写 `collection_status.json`，不会伪造完整 summary。
未来完整质量和 ASR 评测沿用现有评测器，但应单独标记 `streaming_100ms`，
同时注明 RE-USE 原生 8 kHz 带宽，不能覆盖历史 10 s 的指标。
