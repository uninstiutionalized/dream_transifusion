# URGENT2026：四组完整 100 ms 增量流式推理

2026-11-29 用户要求在本地 0、1、2、3 卡完成 Stream.FM、Real-time RE-USE、
RT-SEMamba KD1/KD8 的完整推理。已于北京时间 2026-11-29 16:30:53 启动四组后台进程。
当前是运行记录，不是完整质量或 ASR 评测结果。

## 数据与输出

项目根目录：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
```

输入目录：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy
```

固定清单：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/gse_baseline/runs/gse_baseline_urgent_streaming_100ms/manifests/urgent1023.json
```

1023 条单声道音频，合计 8035.342267 秒（2.23204 小时），最短 0.78 秒、最长 27.8095 秒。
按 fileid 数字升序处理。采样率分布：8k 59 条，16k 191 条，22.05k 73 条，24k 110 条，
32k 130 条，44.1k 260 条，48k 200 条。每个模型都处理同一完整清单。

输出根目录：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/gse_baseline/runs/gse_baseline_urgent_streaming_100ms/urgent1023_local0123_20261129
```

下文文件路径除特别说明外均相对项目根目录；模型输出子目录位于上述输出根目录。

## 生效参数与模型

- 学习率、训练 warmup steps、cond_drop_prob、cfg_strength：均不适用，无命令行 CFG 覆盖。
- batch=1；FP32；关闭 convolution/matmul HF32；每模型 CPU 线程数为 4。
- 每包输入新增 100 ms 音频；EOF 才 flush；仅在文件边界 reset。
- `paced=false`：模拟 100 ms 音频包依次到达，不人为等待墙上时钟；模型只能读取已送入的包，
  没有全前缀重算，也没有 10 秒重置。逐包记录处理耗时、模拟积压和首输出延迟。
- 独立 0.3 秒推理预热，预热后重置全部状态。
- CPU 读写、下混、有状态 soxr HQ 重采样、频谱/幅相处理、逆 FFT 和 OLA；NPU 网络与网络状态。
- 保持已通过 CPU/NPU 对照的实现，保留 RT-SEMamba 精确 GELU 的 erf 修复；不再进行 DSP 迁移。
- Stream.FM 使用 CPU seed137 噪声；RT-SEMamba `end_fade=false`；FLOAT WAV 不裁剪。

| 模型 / 输出子目录 | 本地卡 | 权重（相对项目根） | 配置 / 推理参数 | 原生输出采样率 |
|---|---:|---|---|---:|
| Stream.FM / `streamfm` | 0 | `gse_baseline/weights/streamfm/streamfm_se_predgen.ckpt` | `gse_baseline/sources/streamfm/config/streamfm_se_predgen.yaml`；predictor + Euler 5 步，sigma_e=0.05 | 16 kHz |
| Real-time RE-USE / `realtime_reuse` | 1 | `gse_baseline/realtime_reuse/model.safetensors` | 下述 RE-USE 配置；exit_layer=12，lookahead=0，无 BWE，非迭代采样 | 8 kHz |
| RT-SEMamba KD1 / `rt_semamba_kd1` | 2 | `gse_baseline/rt-semamba/ckpts/g_00766000.pth` | `gse_baseline/rt-semamba/recipes/KD1/KD1.yaml`；非迭代采样 | 16 kHz |
| RT-SEMamba KD8 / `rt_semamba_kd8` | 3 | `gse_baseline/rt-semamba/ckpts/g_00259000.pth` | `gse_baseline/rt-semamba/recipes/KD8/KD8.yaml`；非迭代采样 | 16 kHz |

RE-USE 配置：

```text
gse_baseline/realtime_reuse/recipes/USEMamba_12x1_lr_00002_norm_05_vq_067_nfft_320_hop_160_NRIR_012_pha_0005_com_04_early_005_release_random_layer_GAN_longer_1k.yaml
```

Stream.FM predictor 结构配置为 `gse_baseline/sources/streamfm/config/streamfm_se_predictor.yaml`。
实际 predictor 权重来自组合 `streamfm_se_predgen.ckpt`；另外记录的
`gse_baseline/weights/streamfm/streamfm_se_predictor.ckpt` 不覆盖组合 checkpoint 中的 predictor。

## 本地运行登记

- 本地节点：`szaic-hpc-debug-0003`；容器 hostname：`6fe9680821f1`。
- 容器 ID：`6fe9680821f1`，名称：`ai_chenguanyu_cgy_gse_streaming_npu0123_20261129`。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 单机四卡；物理 0/1/2/3 分别对应 `npu:0/1/2/3`，一模型一进程。
- VC job ID：不适用，本次仅本地 Docker。常驻服务保留，未使用 4–7 卡。
- 容器内 supervisor PID：`52393`；四组推理 PID：`52399`、`52403`、`52407`、`52411`。
- 对应宿主推理 PID：`1347498`、`1347509`、`1347535`、`1347582`；`npu-smi` 确认分别使用 0/1/2/3 卡。
- 启动时 update / 训练目标步数：不适用；推理目标为每模型 1023 条。
- Stream.FM Conda：`/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/streamfm_streaming`。
- 其他三组 Conda：`/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/semamba_streaming`。

启动入口为 `python -m gse_baseline.streaming.run_full_local`，通过现有 Docker 的
`docker exec -d` 独立运行。完整生效命令与实时进度记录在输出根目录 `status.json`；
模型日志为 `logs/<模型>.log`。supervisor 日志为输出根目录同级的
`urgent1023_local0123_20261129.supervisor.log`。

每组 `config.json` 记录 checkpoint、配置、manifest、推理实现 SHA256 及设备/dtype。
每条输出包含 `fileid_*.wav` 与逐包 `fileid_*.timing.json`；
`progress.json` 每完成一条更新，`summary.json` 仅在本组完整结束后生成。
完成后自动核对 1023 条文件覆盖、唯一性、输出采样率、样本数、FLOAT 格式和有限值，
生成各组 `completion_check.json`。四组都结束后写入 `suite_summary.json`。
任何一组失败会明确记为 failed/verification_failed，不标记整套完成。

W&B 使用自定义脚本的结构化导出：每组结束后生成 `wandb_metrics.json`，
run_name 为 `gse_baseline_urgent_streaming_100ms__urgent1023_local0123_20261129__<模型>`。
记录生成参数、逐条/总体 RTF；不声称已同步在线 W&B。
本轮仅推理，DNSMOS、UTMOS、NISQA、CAcc、WER、CER 尚未评测，不能填入虚构质量指标。

按此前 10 条小集的速度估算：Stream.FM 约 41 小时、RE-USE 约 10 小时、KD1 约 6 小时、
KD8 约 23 小时。此估计不是完成状态，实际受本地共享负载影响，以进度和实测 RTF 为准。

启动检查快照（北京时间 2026-11-29 16:34:21）：四组均已产出完整音频，未见运行错误或
算子回退告警；实际配置中的权重哈希、模型配置哈希、精度、CPU DSP、采样参数和 GELU
修复均与先前通过的 10 条验证一致。此快照不是全量完成声明。

| 模型 | 已完成 / 目标 | 当前累计 RTF | 按当前速度估算剩余 |
|---|---:|---:|---:|
| Stream.FM | 1 / 1023 | 18.452 | 41.2 小时 |
| Real-time RE-USE | 3 / 1023 | 4.283 | 9.5 小时 |
| RT-SEMamba KD1 | 6 / 1023 | 2.483 | 5.5 小时 |
| RT-SEMamba KD8 | 1 / 1023 | 10.415 | 23.2 小时 |

前置验证与旧结果见 [100 ms 小集验证](GSE_STREAMING_100MS_20261128.md) 和
[流式实现说明](../docs/GSE_STREAMING_100MS.md)。本轮新目录保留原来的离线、10 秒和 2 秒结果。
