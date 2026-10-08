# CFM 在线复现验证记录

这里记录验证方法和历史结果；当前训练配置、数据和运行方式见
[CFM 在线训练指南](cfm_paper_online.md)。所有短程验证均不等价于完成论文效果复现。

2026-10-08 已清理下述 smoke/压测目录中的 14 个测试 checkpoint 及 9 个对应软链接，
释放约 70.52 GiB；历史日志、指标、配置和验证报告保留。下文保存与恢复结果均为清理前
完成的验证，测试权重现已移除。逐文件清单见
[`runs/smoke_cleanup_20261008.json`](../runs/smoke_cleanup_20261008.json)。
正式训练目录 `runs/cfm_emilia_4x_8npu_20261008/` 未作清理，其配置与代码快照校验未变。

## 基础链路与时长分组

CPU 信号/数据测试：

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_cfm_paper_online.py -v
```

NPU 前端对照：

```bash
PYTHONPATH=src python scripts/verify_cfm_paper_frontend.py \
  --device npu:0 --output runs/cfm_frontend_check.json
```

S3 使用实数 STFT 分量的功率 `real²+imag²`，绕开 CANN 8.2 不支持的 complex abs。
三个代表性长度的 S3/BigVGAN 前端与 CPU 参考误差均小于 1.6e-6；窗函数按原库在
CPU 创建后缓存到 NPU。STFT、Mel、S3 quantize 和 CFM 均在 NPU 运行。
只有数据读取、重采样及退化合成在 DataLoader 的 CPU workers 中运行。
`runtime.dsp_device=cpu` 可显式选择仅前端 DSP 回退，不会移动 S3 或 CFM 模型。

短程测试可以保留完整 Base 架构并减小 batch/crop：

```bash
CFM_PROCESSES=1 bash scripts/launch_cfm_paper.sh \
  --output runs/cfm_paper_smoke --stop-after-updates 2 \
  --set batch.global_frames=512 batch.max_seconds=2 batch.max_samples=2 runtime.num_workers=2
```

初版随机流的 2026-10-08 实测记录保存在 `runs/cfm_paper_20261008/`。
完整 Base 模型参数数为 337,993,316。单卡用 2 秒 crop / 512 帧预算训练 2 步，
保存并恢复至第 4 步。8 卡用正式 153,600 帧预算和 30 秒上限训练 2 步，再从
checkpoint 恢复至第 3 步；三步有效帧数分别为 147,721 / 150,201 / 148,486，
loss 分别为 53.0551 / 51.5337 / 52.7035，梯度均有限。短程且处于 warmup 起点，
这些 loss 只证明训练数值和更新正常，不能用于评价增强质量或收敛趋势。

| 验证 | VC job | 记录 |
| --- | --- | --- |
| 前端数值 + 单卡训练/恢复 | `job-179142881499389221958-chenguanyu` | `frontend.json`、`smoke_v2.log`、`single/` |
| 单机 8 卡正式 batch + 恢复 | `job-179142896254618620391-chenguanyu` | `eight.log`、`eight/metrics.jsonl`、`eight/pairs_rank*.jsonl` |
| 连续训练与断点恢复对照 | `job-179142921280956549693-chenguanyu` | `reference.log`、`resume_verification.json` |

连续训练 4 步与训练 2 步后重启再训练 2 步，CFM 权重和 EMA 权重**逐位一致**，
最大差异为 0；CPU/NPU RNG 状态相同。模型与 EMA 均通过推理架构的 strict state load。
另验证了不同长度样本先提特征再 padding，Mel 有效帧数为 37 / 62 / 187，
有效区与单条 CPU 提取一致，padding 区为零；检查了 LR 在第 1 / 20K / 350K 步的边界值。

镜像为上面的 CANN 8.2 / torch 2.6 镜像。8 卡 job 位于 `szaic-mlops-npu-0004`，
一个 VC task 申请 80 CPU / 480 GiB RAM / 8 NPU，容器内 8 个进程、每进程 2 个数据 worker。
短程跑通用于验证训练链路；没有完成 350K 更新，也没有据此宣称复现论文增强指标。

时长分组的验证记录保存在 `runs/cfm_duration_20261008/`。11 项 CPU 测试覆盖信号退化、
帧预算、全量排序、每轮样本覆盖、多卡分配、跨轮断点恢复、退化种子变化及缓存失效。
在真实 Emilia 时长索引上比较 200 个全局更新（8 卡，共 1,600 个 batch）：随机组批
预计 padding 占比 55.138%，按时长分组后为 0.000125%。相同有效帧量下，包含 padding
的总帧数减少约 55.1%。这只是时长索引估算，不代表训练吞吐提升百分比；两种组法
在相同步数内处理的有效帧数也略有不同。

可复现这个对照：

```bash
PYTHONPATH=src python scripts/benchmark_cfm_batching.py \
  --updates 200 --output runs/cfm_batching_comparison.json
```

本次 NPU 验证使用与前述相同的 CANN 8.2 / torch 2.6 镜像、`pdgpu-sjtu-ai` 队列、
home 原路径挂载。单卡 job `job-179143041501752394783-chenguanyu` 申请
12 CPU / 96 GiB / 1 NPU，使用每卡 19,200 帧、完整 Base 模型，训练 2 步并恢复到第 3 步。
8 卡 job `job-179143052669222724525-chenguanyu` 位于 `szaic-mlops-npu-0004`，
一个 task 申请 80 CPU / 480 GiB / 8 NPU，使用正式全局帧预算。
两者入口均为 `scripts/launch_cfm_paper.sh`，只用 `--stop-after-updates` 限制验证步数。
8 卡完成 4 步后保存并恢复至第 5 步，5 步累计 817 条音频、725,400 个有效 Mel 帧，
实测 padding 为 0；所有 loss 和梯度均有限。单卡与 8 卡的实际 sample path、退化 seed、
microbatch 序号均与采样器直接计算的连续序列一致，包括恢复后的批次；8 卡间没有
重复样本。记录见 `runs/cfm_duration_20261008/validation.json`。

## 4 倍 batch 显存压测

2026-10-08 压测使用 Ascend910B4-1（运行时报告设备总容量约 60.96 GiB）、相同镜像和
挂载路径，结果保存在 `runs/cfm_4x_20261008/`。单卡 job
`job-179143115517954719340-chenguanyu` 申请 12 CPU / 96 GiB / 1 NPU；8 卡 job
`job-179143127108519355631-chenguanyu` 位于 `szaic-mlops-npu-0004`，一个 task 申请
80 CPU / 480 GiB / 8 NPU，容器内 8 进程。单卡验证覆盖同样的每卡 76,800 帧预算。

三组实际极端 batch 每组连续两次前向/反向/AdamW 更新，8 卡均成功，没有 OOM：

| 每卡形状 | 每卡有效帧 | 8 卡中最高 tensor allocated 峰值 |
| --- | ---: | ---: |
| 27 条，约 30 秒/条 | 75,905 | 35.86 GiB |
| 101 条，约 8.1 秒/条 | 76,678 | 22.10 GiB |
| 128 条，约 6.4 秒/条 | 76,560 | 20.98 GiB |

8 卡极端批次压测最高 allocator reserved 为 48.29 GiB，最低步末设备空闲为 10.63 GiB。
单卡最高 allocated 为 34.60 GiB。主卡另持有 EMA；DDP 在其他 rank 上正常同步。

随后重新启动普通时长分组训练，8 卡连续完成 3 次更新并保存 checkpoint，loss 和梯度
均有限，没有 OOM。普通批次各步形状不同，allocator reserved 峰值达到 53.02 GiB，
高于上述极端批次测试；最低步末设备空闲为 5.91 GiB，tensor allocated 峰值为
33.70 GiB。这组短程验证中已观测到的最大内存池保留量为 53.02 GiB；后续正式训练
启动检查时已达到 58.25 GiB，实时值以正式目录的 `memory_rank*.jsonl` 为准。不能仅凭
单一极端形状的结果估计长期变长训练的显存余量。这些结果是短程显存验证，不代表
完整 87,500 步训练已完成，也不能保证长期训练绝无 OOM。
各 rank 的帧数、显存与有限性校验汇总见 `runs/cfm_4x_20261008/validation.json`。

首个单卡尝试因显存查询传入无编号 `npu` 报错，在完成一次优化器更新后的日志阶段退出；
改用模型实际的 `npu:0` 后上述完整重测通过，此错误不是 OOM。

## 本地 W&B、设备和性能

W&B 任务 `job-179143216114659181449-chenguanyu` 完成 8 卡 2 步加恢复后的第 3 步。
loss/梯度与连续训练对照在 1e-6 相对容差内一致，离线 W&B 和各卡显存日志正常，
证据为 `runs/cfm_wandb_verify_20261008/validation.json`。

性能任务 `job-179143342532925412286-chenguanyu` 对照每进程 2/1 线程，各运行 16 步，
排除首步后平均 6.14/6.16 秒。正式容器约 38 秒采样平均占用 15.69 / 80 CPU 核，
没有新增 CPU 限流。已核对 8 个 rank 的 CFM、S3、EMA 和特征张量设备；
未观察到 unsupported/fallback 警告。约 6 秒步耗时主要来自 CFM 前反向和跨卡等待，
不代表已经达到硬件性能上限。

详细分段时间和证据见 `runs/cfm_performance_audit_20261008/audit.md` 与 `summary.json`。

## 推理默认值与 CFG 检查

2026-10-08 将通用采样默认值集中到 `src/sense/inference_defaults.py`：CFG 0.5、
8 个 Euler 步、sway -1；高层入口默认 seed 0。CPU 检查覆盖三套 CLI 参数声明的
默认值及显式覆盖，包括 `cfg_strength=0`、4 步、sway 0 和其他 ODE 方法。
直接调用实际 `CFM.sample` 并使用常量速度预测器，验证默认 8 步分别执行条件/无条件
前向（共 16 次）且速度组合为 2.5；显式关闭 CFG 后 4 步仅执行 4 次条件前向。
原有 4 项滑窗检查、Python 编译、Markdown 本地链接和差异空白检查均通过。

记录见 `runs/cfm_inference_defaults_20261008/check.log`。这验证了参数和采样逻辑，
不代表已完成真实音频的质量评测或所有推理入口的 NPU 适配。正式训练的 `source/`
SHA256 清单核对一致，本次工作区推理改动没有修改其训练快照。
