# Dream 2 步 + CFM 8 步推理测速（2026-10-22）

> 2026-11-24：本文使用的旧 S3 28 层 CFM 训练目录与 checkpoint 已按用户要求删除。
> 本文保留历史测速记录，以下 checkpoint 路径已不可用；见[删除记录](CFM_EMILIA_ESCUS_TRAFFIC_28X1024_20261018.md)。

## 任务

- VC parent job：`job-179265799586210642017-chenguanyu`
- 状态：Completed
- 节点：`szaic-mlops-npu-0007`
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`
- 资源：单个 VC task，4 张 Ascend 910B4 NPU；容器内 4 个独立 shard 进程
- 输入：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`
- 正式推理输出：`runs/inference_urgent26_nonblind_dream2_cfm8_20261022/output/`

## 初始化与配置

- Dream checkpoint：`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`（step 150000）
- CFM checkpoint：`runs/cfm_emilia_escus_traffic_28x1024_20k40k_8npu_20261018/model_60000.pt`
- CFM 架构：DiT，dim 1024，depth 28，16 heads，ff_mult 2，BigVGAN 100-bin Mel
- 正式 CFM 配置：`runs/inference_urgent26_nonblind_dream2_cfm8_20261022/cfm_config.yaml`
- Dream masked decode：2 步
- CFM NFE：8 步
- `cfg_strength=0.5`，`cfg_null_mode=token_and_noisy`，CFM seed=0
- 音频上限：10 秒；Dream 使用 variable-length capped 路径，超过 10 秒按 10 秒窗口切块
- 推理不更新优化器；对应 CFM checkpoint stage-2 训练值为 lr `1.5e-5`、warmup `0`、`cond_drop_prob=0.2`

## 结果

本次每个 shard 处理 2 条，共 8 条，全部成功。总 wall time（含模型加载和首次编译）为 **268.98 s**。

- 每个进程模型加载约 143.8–181.0 s；这是独立进程首次加载开销，不计入单条稳态推理吞吐。
- 每个 shard 的首条推理包含 NPU kernel/图编译预热，耗时 47.4–52.2 s。
- 预热后的第二条耗时 2.78–5.35 s，RTF 为 0.386–0.534；4 条预热后样本平均 3.58 s，平均 RTF 0.480。
- 全部 8 条按音频时长加权的 RTF 为 2.879；该数值被四条首次编译样本显著拉高，不能代表稳态速度。

对照结果如下；每组均为 4 卡、8 条输入、每卡 2 条：

| 路径 | VC job | 总 wall time | 首条平均耗时 | 稳态平均耗时 | 稳态平均 RTF |
| --- | --- | ---: | ---: | ---: | ---: |
| 原始 BigVGAN Mel + checkpoint=true | `job-179265799586210642017-chenguanyu` | 268.98 s | 50.67 s | 3.58 s | 0.480 |
| NPU BigVGAN Mel + checkpoint=true | `job-179265879685692789372-chenguanyu` | 259.66 s | 50.82 s | 3.51 s | 0.468 |
| NPU BigVGAN Mel + checkpoint=false | `job-179265991454833381613-chenguanyu` | **253.99 s** | 50.56 s | **3.15 s** | **0.418** |

三组 smoke 的 WAV、日志和逐文件 manifest 已按要求删除；上表保留汇总结果。正式推理已启动：

- VC parent job：`job-179266082265677812910-chenguanyu`
- 启动状态：Running，单 task、4 NPU，节点 `szaic-mlops-npu-0007`
- 配置目录：`runs/inference_urgent26_nonblind_dream2_cfm8_20261022/`
- 输入 shard：256、256、256、255 条，共 1023 条

正式任务已于 VC job `job-179266082265677812910-chenguanyu` 完成：

- 运行时长：1515.09 s（约 25 分 15 秒）
- 处理：1023/1023，失败 0
- 输出 WAV：1023 个，24 kHz；manifest：1023 行
- 逐条推理耗时平均 4.84 s，中位数 3.87 s；按音频时长加权 RTF 为 0.616
- 其中 601 条在 10 秒上限内走单窗口，422 条超过上限并按 10 秒窗口切块（最多 3 块）
- 输出与 manifest：`runs/inference_urgent26_nonblind_dream2_cfm8_20261022/output/`

## 设备检查

四个进程日志均显示 `device=npu:0` 到 `npu:3`，backend 为 `s3_sense`，并加载了 depth-28 CFM checkpoint。日志没有出现 `fallback`、`Traceback` 或 CPU 执行提示；计时前后已调用 `torch.npu.synchronize()`，因此结果包含排队的 NPU 工作。启动时仅有 CANN/插件 owner mismatch 警告和 Transformers 温度警告，未导致失败。
