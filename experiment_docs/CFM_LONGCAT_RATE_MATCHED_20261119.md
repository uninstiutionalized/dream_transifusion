# LongCat CFM rate-matched token-to-Mel experiment

> 2026-12-01：用户取消本实验；专属配置、训练权重、推理输出、TensorBoard曲线与后续补测已清理。下文保留历史数字和路径作为记录，不能再据此启动任务。见[退役记录](JOINT_CFM_RENAME_LONGCAT_RETIRE_20261201.md)。

> 2026-11-30归档说明：本文引用的闲置smoke/debug/性能测试原输出已清理，小型配置和日志摘要保留。见[本次清理记录](inventory_20261130/CLEANUP.md)。

## 目的

验证 LongCat semantic token（约 16.6667 token/s）在 SenSE CFM Mel 网格（24 kHz、hop 256，93.75 frame/s）上显式时间对齐后，是否能改善 LongCat CFM 的生成质量。历史配置继续使用 `prefix_pad`，本实验通过独立模型配置启用 `rate_matched`。

## 实现

- 配置：`configs/sense_cfm_ascend/emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu.yaml`
- 对齐：先对有效 LongCat token 做 embedding，再在连续 embedding 上沿时间维线性插值到 `round(token_length * 93.75 / 16.6667)` 个 Mel 帧，最后补零并 mask；不对离散 token ID 插值。
- 旧路径：`text_alignment` 默认 `prefix_pad`，旧 LongCat/S3 checkpoint 和配置不变。
- 语义输入：LongCat clean semantic token，官方 normalized float × `32767.0` 约定。
- 数据：Emilia OVRL340 + 合并噪声，统一 10 秒上限和动态分桶。

## 训练配置

- 输出：`runs/cfm_emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu_20261119/`
- 初始化：随机 CFM/DiT；22 层、1024 hidden、8192 codebook
- 设备：本地单机 4 卡，NPU 0–3，同一节点 `szaic-hpc-debug-0003`
- 计划：Stage 1 累计 20,000 updates，Stage 2 累计 60,000 updates（20k + 40k）
- 每卡帧预算：76,800；最大音频长度：10 秒
- 学习率：`7.5e-5`（Stage 1）、`1.5e-5`（Stage 2）
- warmup：`5000 / 0`
- `cond_drop_prob=0.2`
- 推理 `cfg_strength`：训练阶段不适用；计划评测沿用 8-step Euler、`cfg_strength=0.5`
- W&B：`Dream-GSR-CFM`，offline；run name `emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu`

## 启动核验

两次 update 的临时输出保留在
`runs/cfm_emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu_20261119_smoke2/`；首次接口遗漏的失败记录保留在同目录的 `_startup_fail` 目录。修正 `DiT -> TextEmbedding` 参数转发后，4 个 rank 均打印：

```text
text_alignment=rate_matched
tokenizer_device=npu:<rank>
dsp_device=npu:<rank>
```

两步 loss 为 `43.4448`、`42.6797`，第二步耗时约 `4.27 s`，W&B offline run 正常创建，梯度和张量均有限。

## 正式任务状态

正式任务使用本地 Ascend CFM 容器（容器 ID `083cf2898af1`，物理 NPU 0–3）后台运行，日志为输出目录下的 `docker_launch.log`。当前已完成约 104 updates，稳定步耗时约 4.2 秒，最近 30 步平均 loss 约 41.56，尚未到 20k checkpoint，暂不能据此判断质量提升；完成 20k/60k checkpoint 后使用同一 URGENT 评测链路比较 DNSMOS、UTMOS、NISQA、CAcc、WER、CER。
