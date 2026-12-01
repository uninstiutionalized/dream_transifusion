# 流式基线准备与小样本验证

项目根：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`。
协议与命令：[100 ms 流式入口](../docs/GSE_STREAMING_100MS.md)。

- 输入：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
- 输出：`gse_baseline/runs/gse_baseline_urgent_streaming_100ms/`（相对项目根）。
- 固定清单：`manifests/urgent10.json`，10 条共 89.11 s，包含 0.78–27.81 s 及 16/24/32/44.1/48 kHz；另有 `manifests/edges.json`。
- 本地容器：`d179461867ff` / `ai_chenguanyu_cgy_gse_baselines_20261126`。
- 宿主节点：`szaic-hpc-debug-0003`。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`；无 VC job ID。
- CPU/NPU 验证均为 batch=1，FP32，4 CPU threads；2026-11-29 用户已授权共享本地物理 0–3 卡，NPU 验证见下节。
- 学习率、warmup step、cond_drop_prob、cfg_strength、训练 update：均不适用，未训练。
- Stream.FM：5 Euler steps；RE-USE：exit12/lookahead0；RT-SEMamba：KD1/KD8 对应官方权重。
- W&B：每个完成目录中的 `wandb_metrics.json` 为结构化可导入记录；没有将其误报为已在线同步。

## 本地 0–3 卡 NPU 验证（2026-11-29）

用户明确指定本地 0、1、2、3 卡并说明显存足够，已启动四个独立推理进程。没有使用 VC，
没有停止常驻服务或其他训练。启动时四卡空闲 HBM 约 44–57 GB。

- 容器：`6fe9680821f1`，`ai_chenguanyu_cgy_gse_streaming_npu0123_20261129`；节点 `szaic-hpc-debug-0003`。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 同一个容器映射物理 `0,1,2,3`，进程分别选择逻辑 `npu:0` 至 `npu:3`。
- 输入为上述 `urgent10.json` 的 10 条音频和 `edges.json` 的 4 条边界样本；每次新增 100 ms。
- 四组均 batch=1、FP32、4 CPU 线程；关闭 NPU convolution/matmul HF32。学习率、warmup、cond_drop_prob、cfg_strength、训练步数均不适用。
- 输出根：`gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu0123_20261129/`。
- 启动入口：`gse_baseline/streaming/verify_local_npu.sh MODEL npu:N OUTPUT_ROOT`。

| 物理卡 | 子目录/模型 | 官方 checkpoint | 推理配置 |
|---|---|---|---|
| 0 | `streamfm` | `gse_baseline/weights/streamfm/streamfm_se_predgen.ckpt`（含 predictor） | Euler 5 步、sigma=0.05 |
| 1 | `realtime_reuse` | `gse_baseline/realtime_reuse/model.safetensors` | exit_layer=12、lookahead=0、8 kHz |
| 2 | `rt_semamba_kd1` | `gse_baseline/rt-semamba/ckpts/g_00766000.pth` | 有状态逐帧、16 kHz |
| 3 | `rt_semamba_kd8` | `gse_baseline/rt-semamba/ckpts/g_00259000.pth` | 有状态逐帧、16 kHz |

每组 `status.txt` 记录当前阶段，`urgent10.log`/`edges.log`/`invariants.log` 记录输出与错误；
`urgent10/`、`edges/` 保存 FLOAT WAV、逐包耗时和结构化 W&B 指标。
后续在 `cpu_npu_parity.json` 与 `edges_cpu_npu_parity.json` 记录预设容差下的数值比较。
最终状态：四组 `status.txt` 均为 `complete`；每组 10 条真实音频和 4 条边界样本的 CPU/NPU
对照全部通过，分包不变性、重置、未来输入隔离、官方前向与前端对照全部通过。
Stream.FM 的完整 predictor + Euler5 整段/逐帧采样对照也通过（max_abs=5.59e-8）。
没有观测到网络算子 CPU 回退告警；CPU 频谱与波形合成是显式设备安排。当前速度尚未实时。

### URGENT10 数值与速度结果

2026-11-29 本地共享物理 0–3 卡，四组各 10 条、89.11 s 音频已完成，并全部通过 CPU/NPU 波形门限。
以下为每模型一个独立进程、batch=1、FP32 的实际结果，不是文件并行的合计吞吐量。
计时包含重采样、CPU 频谱、设备传输、NPU 网络、CPU 波形合成和 EOF flush；模型加载、
首次初始化与独立 0.3 s 预热不计入 RTF。Profiler 和逐层误差诊断另行运行，不混入此表。

| 物理卡 | 模型 | 加权 RTF ↓ | 100 ms 包 P50 / P95（ms）↓ | 10 条最大 NRMSE ↓ | CPU/NPU 波形检查 |
|---|---|---:|---:|---:|---|
| 2 | RT-SEMamba KD1（精确 GELU） | 2.7185 | 266.9 / 340.2 | 3.40e-5 | 10/10 通过 |
| 1 | Real-time RE-USE | 4.2753 | 507.1 / 683.8 | 3.15e-6 | 10/10 通过 |
| 3 | RT-SEMamba KD8（精确 GELU） | 10.3592 | 1027.5 / 1283.5 | 3.05e-6 | 10/10 通过 |
| 0 | Stream.FM predictor + Euler5 | 18.3436 | 1761.2 / 2327.2 | 2.50e-6 | 10/10 通过 |

通过门限为整段 FLOAT WAV 的 NRMSE≤1e-3、RMSE≤1e-4、max_abs≤1e-2，同时满足；没有裁剪后再比较。
四组都能连续接收新增 100 ms 并维护历史，但当前 Ascend 逐帧实现均未达到实时所需的 RTF<1。
包耗时受重采样分组及尾包影响，因此 P50 不等于 RTF×100 ms。RE-USE 部分输入直到第二个包
才首次输出；100 ms 送包粒度不等于固定 100 ms 端到端延迟。

汇总文件：`npu0123_20261129/report.json`；逐包耗时在各模型 `urgent10/*.timing.json`。
各组 `urgent10/wandb_metrics.json` 使用包含 suite/model/stage 的唯一 run name，为可导入的结构化记录，
不是已经在线同步的 W&B run。本次不是完整 1023 条质量/ASR 评测，未新增 DNSMOS/WER 表。

首次启动在 CANN 初始化时报缺少 `attr`，未进入模型推理。错误日志保存在
`npu0123_20261129_init_failed/`。按照 CANN `te` 的依赖清单，在独立环境补齐
attrs/psutil/tornado 等，并锁定 NumPy 1.26.4、ml-dtypes 0.5.4；两环境 `pip check` 通过，
实际 NPU 张量计算通过后重启上述四组测试。没有改动共享用户 site-packages。

### RT-SEMamba 精确 GELU 差异

第一次 NPU KD1 完成 10 条，但只有 4/10 通过 CPU/NPU 波形门限。逐层定位首次明显误差位于
`mlp_after_mamba.0.mlp.1` 的 `nn.GELU(approximate="none")`，输入 NRMSE=8.49e-7，输出变为 8.80e-4。
同样输入的独立算子检查发现，在本机 torch_npu 2.6/CANN 8.2.RC1 上，`none` 与 `tanh` 返回相同近似结果：
相对 CPU 精确 GELU 最大差 4.735e-4，相对 CPU tanh GELU 最大差 4.77e-7。
设置 `ACL_PRECISION_MODE=must_keep_origin_dtype` 不能消除差异。

改用 `.5*x*(1+erf(x/sqrt(2)))` 的 NPU 实数算子组合后，单算子相对 CPU 精确 GELU 最大差 9.54e-7。
仅在新流式适配器的 RT-SEMamba 实例上替换 `approximate="none"` 的 GELU；未改变权重、输入或历史离线代码。
新增验证门限确保此替代实现继续匹配 CPU。KD1 与 KD8 已按相同推理配置重新测试；
原 KD1 完整结果/逐层诊断与 KD8 中途停止结果分别保存在 `rt_semamba_kd1_before_gelu_fix/` 和
`rt_semamba_kd8_before_gelu_fix/`，不能拿它们作为修复后的最终结果。
算子证据见 `rt_semamba_kd1_before_gelu_fix/gelu_operator_probe.json`，逐层证据见同目录
`first_frame_default.json`、`first_frame_keepfp32.json`。

### RE-USE 算子开销诊断

完成正式速度测试后，使用物理卡 1 对 `fileid_810.flac` 的 3 个连续 100 ms 包执行独立 profiler；
先推进 5 包作为预热，仍沿用官方 exit12/lookahead0、FP32 与有状态前端。
有效输出为 `realtime_reuse/profile_packets_v2/`，汇总 `analysis.json`；`profile_packets/` 是
首次诊断 API 名称错误产生的无效输出，不用于结论。

3 包共记录 46,368 个 NPU kernel，单 kernel 中位耗时 4.12 us，累计 kernel 时长 273.04 ms。
主要调用包括 10,176 次设备 TensorMove、9,600 次 Mul、5,376 次 Add；CPU 侧还有大量
slice/as_strided、临时张量分配和下发。这里的 TensorMove 是设备算子，不能误称为全部 CPU/NPU 传输。
Profiler 中 3 个包分别耗时 743/864/717 ms，明显含 profiler 额外开销，不能替代正式 RTF。
采集结束有 RECORD 状态提醒，但最终 trace 确认包含全部 3 个 packet 标记及对应 kernel，
后续脚本已显式设置 active=3 的采集 schedule。
该证据支持进一步优化小算子下发/融合和包内多谱帧计算，不能据此承诺已经达到实时。

## 来源版本

| 来源 | revision |
|---|---|
| sp-uhh/streamfm | `ab2700c1154acc5c2ce67a5344182028336413f5` |
| sebraun-msr/realtimemeanflowspeechrestoration 演示 | `df4a5c483165ae7cd20eff94dd042217bd808458` |
| RoyChao19477/RT-SEMamba | `0c9e8c7c42caadd7badb6cc145c8af93f760863c` |
| nvidia/Real-time_RE-USE | `4c0c186272ca853cd18d832fc5c28777b62f32d1` |

下载权重的哈希见 `gse_baseline/weights/streamfm/manifest.json`；每次推理 `config.json` 记录实际加载权重哈希。
RMFSR 只有作者演示网页与音频，没有可验证的官方推理实现/权重，暂不能作为可运行基线。

## 验证状态

四个模型的 CPU 状态不变性、官方前端和网络前向对照均已通过：

| 模型 | 验证文件（相对输出目录） | 官方整段/逐帧网络幅度或实数输出 max_abs |
|---|---|---:|
| Stream.FM | `validation/streamfm_cpu_invariants.json` | predictor 2.98e-7；flow 6.56e-7 |
| RE-USE | `validation/reuse_cpu_invariants_v2.json` | 4.89e-8 |
| RT KD1 | `validation/kd1_cpu_invariants_v2.json` | 1.91e-6 |
| RT KD8 | `validation/kd8_cpu_invariants.json` | 1.07e-6 |

完整 Stream.FM predictor＋5 Euler 的波形对照 max_abs=4.84e-8，NRMSE=8.82e-7，
见 `validation/streamfm_sampling_cpu.json`。10 种输入/输出采样率组合的重采样、不同分包和双声道下混
检查通过，见 `validation/dsp_resampling.json`。这些均为 CPU 验证，不代表 CPU/NPU 一致性已验证。

10 条实际音频输出为 `rt_semamba_kd1_cpu/`、`realtime_reuse_cpu/`、
`rt_semamba_kd8_cpu_parallel/`、`streamfm_cpu_parallel/`。后两组按音频分成 5 个 CPU 进程，
每进程 4 线程；音频内部仍逐帧有状态，不能将这种文件并行的总吞吐量当成单路实时性能。
各组 4 条边界输入位于 `<model>_edges_cpu/`。
RT KD8 的 `rt_semamba_kd8_cpu/` 是改为文件并行前停止的部分结果，不作为完成组。
并行组的 `collection_status.json` 显示实时完成数，只有全部音频完成后才生成根目录 `summary.json`。
本次未执行完整 1023 条质量/ASR 评测，没有新的 DNSMOS/WER 表。

2026-11-29 14:36 中国时间检查：KD1 10/10、RE-USE 9/10、KD8 并行组 6/10、Stream.FM 并行组 5/10；
后续进度以 JSON 为准。四组各 4 条边界输入均已完成，无非有限输出或长度错误。
KD1 `--paced` 实际时钟送包也已跑通，输出位于 `rt_semamba_kd1_cpu_paced/`。
该次快照时 NPU 尚未启动：物理 0–3 卡有常驻语音服务，4–7 卡有其他训练进程；未终止或抢占它们。
快照见 `validation/npu_wait_snapshot.txt`。随后用户明确允许共享 0–3 卡，后续 NPU 对照和计时见本文前面的本地验证记录。

当前 CPU 参考实现尚不实时。已完成 KD1 10 条的加权 RTF=7.070；CPU 线程探针对 KD8 第一条
测得 1 线程 69.65、4 线程约 38、16 线程 32.67，增加线程收益有限。
镜像 Python 4 线程与新 Conda 16 线程同一条 KD8 输出完全一致，见 `validation/kd8_environment_parity.json`。
这些是本机并行 CPU 验证条件下的观察，不是论文硬件的性能复现或 NPU 延迟。

已观察到 RT-SEMamba 首尾有超出 [-1,1] 的样本，因此保存 FLOAT WAV 并记录峰值和潜在饱和比例。
峰值位置在最开始 0–3 个采样点。使用修改后的频谱核对增量 OLA 与 PyTorch 官方 ISTFT，
最大误差 7.71e-7（`validation/dsp_synthesis.json`）；边界小窗权重会放大模型频谱不一致，
不能用裁剪掩盖。没有悄悄给模型增加 fade-in。

## Stream.FM 上游逐帧入口修补

适配器仅对本次模型实例修补两处上游缺失初始化，不改官方权重或整段参考实现：

1. 普通 `CausalConv2d` 没有定义 `depthwise_separable`，`forward_step()` 却读取它；补为 False。
2. ResNet `init_state()` 返回 5 项，但 `forward_step()` 解包第 6 个未使用的 `state_se`；补占位 None。

PyYAML 对 `init_scale: 1e-5` 会读成字符串，按 Hydra 的数值含义转成 float。
频谱窗直接使用 checkpoint 中的 window，检查 alpha=0.5、beta=1。
组合权重内的 predictor 覆盖外部 predictor，与官方 `inference.py` 加载顺序一致。

## 环境安装备注

首次 pip 安装未隔离用户 site-packages，触碰了共享用户 NumPy/SciPy；已停止该安装，
恢复并确认用户目录仍为 NumPy 2.2.6 / SciPy 1.15.3。后续安装与启动固定设置 `PYTHONNOUSERSITE=1`。
新环境使用 NumPy 1.26.4 / SciPy 1.15.2，不与共享用户环境混用。
中断卸载遗留的 `~cipy*` 已从用户 site-packages 移至
`/aistor/sjtu/hpc_stor01/home/chenguanyu/.cache/gse_streaming_install_recovery_20261129/` 保留，避免 pip 持续报 invalid distribution。
