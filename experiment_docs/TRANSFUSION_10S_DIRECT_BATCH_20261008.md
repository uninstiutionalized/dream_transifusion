# Transfusion：10 秒、直接动态帧 batch（2026-10-08）

> **已停止（用户要求）**：2026-10-08 17:19 北京时间停止正式任务
> `job-179144708147504399079-chenguanyu`。`vc delete` 成功，随后 `vc list --job ... --show-all`
> 确认 task 已移除。四个 rank 最后记录均为 Stage 1 update **185**，消费游标 `(1,16)`，
> 累计有效音频 **163.7798 小时**。未到首次 1000 步保存点，没有正式 checkpoint 或
> `latest.json`，不能从第 185 步续训。已有配置、源码快照、JSONL、W&B 离线日志、
> TensorBoard 和诊断输出全部保留；未删除文件，未改动其他 CFM 任务。未经用户后续要求不重启。

用户明确要求：OOM 就减小真实 batch，增加训练步数保持总帧数大致相同；
最长先限制 10 秒，复用此前 CFM 的时长排序和在线裁剪逻辑。
因此取消额外 9600 帧 / 16 条的微批拆分；保留用户此前指定的 4 卡累积 2 次。
当前 4 卡每次 optimizer update 恰好两次前后向；8 卡每次一次。
旧配置、输出及冻结源码保留，见[上一版实验](TRANSFUSION_FRAME_TRAINING_20261008.md)。

## 数据、模型与训练量

- clean 清单不变：Emilia + MLS，原始音频 0.5–30 秒、OVRL > 3.40；语言概率 7:2:1。
- 复用 `enhance_cfm.batching.FrameSampler` 和 `enhance_cfm.data.Pairs`：
  每窗口抽 65536 个文件，按 `min(时长, 10s)` 排序组批再打乱；超过 10 秒随机裁剪。
- 每次单卡 batch 最多 38400 padded Mel 帧 / 128 条，不再进一步拆分。
- 两支 Qwen3-0.6B 全参，FM 梯度可回传语义分支；noisy Mel 前缀和输入时间嵌入保持。
- GT 0.8 / drop 0.2 / predicted 0；推理 CFG 与采样步数不适用于本次纯训练。
- W&B 离线、TensorBoard、每 rank JSONL；当前配置每 1000 update 保存 checkpoint。

| 方式 | 单卡每次帧上限 | 前后向次数/update | 全局有效帧上限/update | Stage 1 | Stage 2 新增 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 当前 4 NPU | 38400 | 2 | 307200 | 100000 | 200000 |
| 同预算 8 NPU | 38400 | 1 | 307200 | 100000 | 200000 |
| 4 NPU 不累积（未采用） | 38400 | 1 | 153600 | 约 200000 | 约 400000 |

使用实际时长索引、16 个窗口 / 1048576 次抽样重估，平均每次全局 update 有效帧为
298514.7552，padding 0.8684%。30 万步约 895.544 亿有效帧；
旧计划 580364.1682 × 15 万 ≈ 870.546 亿帧，新计划比旧计划多 2.87%。
两阶段分别保持该比例。审计：`runs/transfusion_10s_frame_budget_20261008.json`。
这表示近似相同的音频暴露量，不保证训练轨迹或收敛结果相同。

| 阶段 | 配置 | 语义 LR | 声学 LR | warmup | 初始化 |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | `configs/transfusion/qwen3_06b_prefix_10s_stage1.yaml` | 5e-5 | 1e-4 | 两支均 2000 | Qwen3-0.6B-Base，新增层随机 |
| 2 | `configs/transfusion/qwen3_06b_prefix_10s_stage2.yaml` | 1e-5 | 2e-5 | 0 | 正式 Stage 1 第 100000 步，保留 Adam |

Stage 1 首步实际 LR 为 2.5e-8 / 5e-8。warmup 翻倍以保持近似相同的预热帧量。
Qwen 初始化路径：`/aistor/sjtu/hpc_stor01/home/chenguanyu/llm/Qwen3-0.6B-Base`；
不预加载诊断或短测 checkpoint。Stage 2 仅承接正式 Stage 1。

## 验证与运行登记

镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
单卡容量测试在本地 `szaic-hpc-debug-0003`，容器 `5c2a531f8a75`，1 NPU / 4 CPU 线程，
输出 `runs/transfusion_10s_direct_single_20261008`，目标 3 次更新。
覆盖最长序列、最高总帧数和最多样本三类实际数据 batch；没有梯度累积。
71 项测试通过，包括原始采样 batch 边界、超限报错、两份 batch 梯度与合批一致、
4/8 卡采样票据等价、阶段衔接和 Ascend 数值/设备测试。
一次入口兼容性测试发现 no-noisy 默认入口未同步新配方，修复后全套通过。

单卡真实数据测试已完成并保存 `stage1/model_3.pt`，容器 exit 0：

| update | 条数 | 音频秒 | 前后向次数 | 总秒 | 数据等待秒 | 累计峰值 allocated GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 41 | 406.13 | 1 | 18.276 | 4.302 | 32.29 |
| 2 | 120 | 399.74 | 1 | 10.006 | 0.673 | 38.35 |
| 3 | 128 | 386.98 | 1 | 9.061 | 0.132 | 38.35 |

首步包含初始化/编译和首次数据等待，不作稳态速度。峰值 reserved 46.03 GiB。
`stage1/devices_rank0.json` 确认两支模型及 Whisper/S3/投影层的实际输入均在 NPU；
只有必要的频谱 DSP 在 CPU。loss 和梯度有限，没有 OOM。

4 卡两阶段短测：本地同机，容器 `2752ca5c85de`，每卡 4 CPU 线程；
输出 `runs/transfusion_10s_direct_fourcheck_20261008`，目标 balanced 2 + hard 2 次更新，
两次参考 batch 累积；强制 GT/drop 模式以覆盖两分支，不触发预测 token。
Stage 2 仅在此独立短测内继承其 Stage 1，正式训练不会使用这些权重。
4 卡 Stage 1 已完成两次更新并保存 `stage1/model_2.pt`；
第二次更新 20.326 秒，4 rank 峰值 allocated 43.74 GiB / reserved 54.42 GiB。
744 条真实票据与 FrameSampler 完全匹配，四卡模型实际输入均在各自 NPU，
每个 rank 恰好两次前后向；审计 `stage1/verification.json`。
Stage 2 也完成 update 3–4，保存 `stage2/model_4.pt`，容器 exit 0；
恢复游标 `(0,2)`、结束 `(0,4)`，856 条票据校验通过，Adam 随模型继承。
第二次更新 18.667 秒，4 rank 峰值 allocated 43.75 GiB / reserved 56.83 GiB，
两阶段均无非有限 loss/梯度或 OOM。阶段验收：`stage2/verification.json`。

正式 parent job：`job-179144708147504399079-chenguanyu`；
task：`job-179144708147504399079-chenguanyu-master-0`。
2026-10-08 已提交，固定 `szaic-mlops-npu-0007`，一个 task / 4 NPU / 40 CPU / 384 GiB。
显式挂载用户 home，容器内绝对路径与宿主一致；不设置 VC 可见卡号。
`vc list --job ... --show-all` 已确认 Running / 4 NPU / 节点 0007；
四个 `TF_SETUP` 具有同一 task hostname，各自设备 npu:0–3。

正式输出：`runs/transfusion_10s_frames_4npu_20261008`；
源码和配置快照：`source/`、`source_sha256.json`、`stage1.yaml`、`stage2.yaml`。
容器 source CANN 后，在冻结源码目录执行：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
python scripts/train_transfusion_two_stage.py --num-processes 4 \
  --stage1-config ../stage1.yaml --stage2-config ../stage2.yaml
```

旧 30 秒/9600 微批任务 `job-179144340409717805555-chenguanyu` 已按新配方替换而停止，
停止后 `vc list --job ... --show-all` 确认旧 task 已删除。
最后持久化 update 51 / 87.89 有效音频小时；尚未到其 5000 步 checkpoint，
没有可续训权重，本次不计入新计划。全部旧文件、日志、源码快照保留，未删除 runs 数据。
两个独立 CFM 任务未作更改。

## 正式启动验收

已校验四卡共同完成 update 5。`runtime.json` 中 `smoke=false`、`stress=false`、
`resume=null`，两支均全参，FM 语义梯度开启，内部拆分为零。
首两次更新 744 条票据的文件、退化 seed、阶段及消费游标均与采样器一致，
所有实际输入在对应 rank 的 NPU；两支 Transformer 各训练 440467456 个参数。
每条已观察更新日志均为 `forward_backward_passes=accumulation_batches=2`，
音频最长 10 秒（用于容量检查的向上取整最大 938 Mel 帧）。

| 正式 update | 秒/update | 数据等待秒 | 全局有效帧 |
| ---: | ---: | ---: | ---: |
| 1（初始化） | 37.694 | 12.552 | 299826 |
| 2 | 20.442 | 0.119 | 300995 |
| 3 | 21.264 | 0.088 | 299837 |
| 4 | 18.585 | 0.150 | 301493 |
| 5 | 21.618 | 0.089 | 299833 |

update 2–5：均值 **20.477 秒**、P50 **20.853 秒**、范围 **18.585–21.618 秒**。
这是已观察的启动阶段耗时，动态 batch 长度变化时耗时也会变化。
4 rank 峰值 allocated **43.752 GiB**、reserved **54.420 GiB**，无 OOM；
`vc exec` 内 `npu-smi info` 确认一进程一卡、设备健康 OK，HBM 使用
57308–60202 MiB / 65536 MiB（约 55.96–58.79 GiB，含驱动及运行时）。
NPU 利用率瞬时截图仅作运行状态确认，不作为吞吐证明。
所有已观察更新预测比例/生成 token 数均为零；第 2 步 drop 比例 0.1981。
5 步累计有效音频 4.4531 小时，游标 `(0,5)`。

输出根 `runs/transfusion_10s_frames_4npu_20261008` 中：

- `stage1/verification.json`：逐票据、帧上限、累积次数、rank 一致性和设备验收。
- `stage1/train_rankN.jsonl`、`stage1/devices_rankN.json`：损失、LR、耗时、显存和设备审计。
- W&B project `Dream-GSR-Transfusion`，offline run ID **`r0e549ck`**；
  `stage1/wandb/offline-run-20261008_161304-r0e549ck/`，并行记录 `stage1/tensorboard/`。
- 正式首个 checkpoint 将在 update 1000 保存；当前尚无正式 checkpoint。
- 纯训练，无推理音频和质量指标文件；默认推理参数保存在配置中，为 8 步、CFG 0.5。

同节点 4 NPU 的 `--resume` 用法要求已有完整 checkpoint；本任务在第 185 步停止，
因此不具备该续训条件。完整快照及两阶段配置已固化并保留。

诊断起因与 76800 帧 OOM 证据见[无累积排查记录](TRANSFUSION_NOACCUM_DEBUG_20261008.md)。
模型结构见[架构说明](../docs/TRANSFUSION_GSE.md)。

后续性能复核：最近 50 步约 21.1 秒/update，全计划线性估计约 73 天。
阶段/算子耗时、CFM 差异和优化候选见[瓶颈诊断](TRANSFUSION_BOTTLENECK_20261008.md)。
