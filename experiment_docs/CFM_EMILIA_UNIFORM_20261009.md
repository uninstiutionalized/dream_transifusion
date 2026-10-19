# CFM 数据消融：仅 Emilia、逐条等概率抽样

2026-10-09，基于正在运行的
`runs/cfm_emilia_mls_lang721_30k60k_8npu_20261008/` 新增独立实验。
保留原 Emilia+MLS、EN:ZH:其他 = 7:2:1 混合模式及其任务。
本次不运行 smoke 或独立测试任务，按用户要求直接提交正式训练。

## 对照设置

| 项目 | 原混合实验 | 本次消融 |
| --- | --- | --- |
| Clean 数据 | Emilia + 七个 MLS 来源 | 仅保留原配方中的 Emilia |
| 抽样 | EN:ZH:其他 = 7:2:1，组内文件等概率 | 所有 Emilia 文件等概率、有放回随机抽样 |
| 语种 | 原混合语种 | DE / EN / FR / JA / KO / ZH |
| 原始采样率 | 含 16 kHz MLS | 24 / 32 / 44.1 kHz |
| 保存间隔 | 2,500 步 | 10,000 步（用户指定） |

除数据成员、抽样权重及指定的保存频率以外，复用原实验实际运行的代码快照和配置。
这是一项同时移除 MLS 与语言重加权的联合消融；效果变化不能单独归因于 MLS 采样率。
沿用质量与时长过滤后的 Emilia 成员，不重新过滤或扩大到其他 Emilia 清单。
噪声、RIR、balanced/hard 退化策略、模型结构、损失、条件、随机种子、优化器、
时长组批、最大时长和学习率调度均保持原基线设置。

## 抽样定义

新配方把每个 Emilia 来源的 `weight` 设为该清单的文件数。
原采样器先按来源权重抽来源，再在来源内均匀抽文件，因此任一文件的概率为
`N_source / N_total × 1 / N_source = 1 / N_total`。
语言字段仅保留元数据用途，不参与额外分层、平衡或固定配额。
先随机抽取 65,536 条候选，再沿用原采样器按时长组 batch 并打乱批次；
时长分组不会删除或补抽候选，不改变文件被抽中的概率。

| 语种 | 文件数 | 自然抽样概率 |
| --- | ---: | ---: |
| DE | 108,959 | 1.2739% |
| EN | 3,603,911 | 42.1351% |
| FR | 83,066 | 0.9712% |
| JA | 151,573 | 1.7721% |
| KO | 15,918 | 0.1861% |
| ZH | 4,589,802 | 53.6616% |
| 合计 | 8,553,229 | 100% |

原始采样率文件数：24 kHz 3,901,975；32 kHz 4,024,042；44.1 kHz 627,212。
CFM 波形/Mel 统一使用 24 kHz；S3 tokenizer 仍按基线从 clean 音频的 16 kHz
重采样副本提取 GT token。这与把原本只有 16 kHz 带宽的 MLS 用作 clean 目标不同。

## 训练参数

- 随机初始化 CFM/DiT，不加载 CFM checkpoint，不从原混合实验续训。
- 单 VC task、8 NPU、80 CPU、480 GiB，单节点。
- 每卡含 padding 帧上限 76,800；全局上限 614,400；每卡最多 128 条；最长 30 秒。
- 第一阶段 balanced：30,000 步，峰值 LR 7.5e-5，warmup 5,000 步；首步 LR 1.5e-8。
- 第二阶段 hard：再训练 60,000 步，累计 90,000 步，起始 LR 1.5e-5，无 warmup。
- 学习率沿用原阶段调度；各阶段结束时降至该阶段起始/峰值 LR 的 10%。
- clean Mel 全遮盖、noisy Mel 不遮盖，`audio_drop_prob=0`，`cond_drop_prob=0.2`。
- 种子 666，BF16，activation checkpointing，冻结的 S3-v1，EMA、AdamW 不变。
- 每 10,000 步保存完整 checkpoint，保留全部；阶段结束和最终结束沿用原保存逻辑。
- 训练不使用 `cfg_strength`；配置保留后续推理默认 8 步、CFG 0.5。
- W&B 离线记录及 TensorBoard，日志与 checkpoint 均写入本实验目录。

## 配置、输出与复现

- [训练配置](../configs/sense_cfm_ascend/emilia_uniform_two_stage_8npu.yaml)
- [Emilia 等概率数据配方](../configs/data/archive/emilia_ovrl340_duration_uniform.yaml)
- [准备脚本](../scripts/prepare_cfm_emilia_ablation.py)
- [原基线记录](CFM_CURRICULUM_20261008.md)
- 输出：`runs/cfm_emilia_uniform_30k60k_8npu_20261009/`

准备脚本直接复制原基线的 `source/`，避免工作区后续修改成为额外实验变量。
`source/data_recipe.yaml` 为实际数据配方，`source/duration_index.json` 仅保留 Emilia
对应的已有时长索引记录；路径/时长二进制文件复用原只读数据。
`ablation.json` 记录成员、语言自然概率和原基线；`source_sha256.json` 记录代码及配置快照。

从仓库根目录准备新的独立输出：

```bash
python3 scripts/prepare_cfm_emilia_ablation.py \
  --baseline runs/cfm_emilia_mls_lang721_30k60k_8npu_20261008 \
  --output runs/NEW_EMILIA_UNIFORM_RUN
```

在已分配的同镜像、单机 8 NPU task 中运行新目录的
`source/enhance_cfm/launch.sh <新目录绝对路径>`，不传 `--resume`。

本次尚无增强推理输出或质量指标；训练开始后的模型 checkpoint 位于上述输出目录，
训练指标为 `metrics.jsonl`。

## 首次提交（已取消）

- 账号：`guxiaoyu`；提交时间：2026-10-09 20:51:33（Asia/Shanghai）。
- Job：`job-179155029293164743944-guxiaoyu`。
- Task：`job-179155029293164743944-guxiaoyu-master-0`。
- 原基线 job：`job-179143974019750393898-chenguanyu`。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 队列：`pdgpu-sjtu-ai`；请求节点：`szaic-mlops-npu-0003`。
- 调度返回的 task 资源为 8 NPU、80 CPU、480 GiB，只有一个 task。
- 提交后检查状态为 **Pending**，节点尚为 `<none>`，没有开始训练、没有 checkpoint。
  调度工具尚未提供具体排队原因，不能把已提交等同于已正常启动。
- 完整启动命令和参数记录于实验目录的 `job.json`。

## 2026-10-10 取消固定节点后重新提交

用户要求以后默认由调度器自动分配节点，不指定 `--nodelist`。
原任务 `job-179155029293164743944-guxiaoyu` 在 Pending、未启动训练时取消。
首次自动分配任务为 `job-179161594438502445329-guxiaoyu`，调度器立即分配节点 0006
上的 8 卡，但启动时加载账号用户目录中的 Triton，与镜像 PyTorch 不兼容，在训练前退出。
保留错误日志，以 `PYTHONNOUSERSITE=1` 禁用用户 Python 包后重新提交。
第二次任务 `job-179161601393653215946-guxiaoyu` 在安装日志依赖时遇到 pip 软件源证书
错误，也在训练开始前退出。新增实验目录 `run.sh`：禁用用户包，使用节点临时 venv
继承镜像包，通过官方 PyPI 安装日志依赖，并使用相同版本的 Accelerate 入口。
训练源码快照和训练配置未修改，依赖记录写入 `runtime_packages.txt`。
第三次任务 `job-179161608648645087487-guxiaoyu` 同样在训练前因集群 HTTPS 证书
错误退出，官方 PyPI 也受影响。启动脚本仅针对 `pypi.org` 和 `files.pythonhosted.org`
设置 pip trusted-host 后重提。
第四次任务 `job-179161618060757234836-guxiaoyu` 的软件源未返回可安装版本，仍在训练前退出。
最终取消在线安装：`run.sh` 设置 `PYTHONNOUSERSITE=1`，通过独立 `logging_packages/`
仅暴露基线账号已有的 TensorBoard 及日志依赖；不引入其 torch/numpy/triton。
实验快照启动脚本把 pip 安装替换为日志模块导入，SHA256 清单同步更新；所有训练 Python
代码及训练配置保持基线版本。此前尝试的 venv 和 pip trusted-host 已从最终启动器移除。
当前任务为 `job-179161630222161076953-guxiaoyu`，task 为
`job-179161630222161076953-guxiaoyu-master-0`，自动分配单机节点 0006、8 NPU，
状态 Running；训练进度以 `metrics.jsonl` 为准。
2026-10-10 启动后已观察到第 6 次正式更新完成，loss=42.4788、梯度范数=31.5438，
累计有效帧 3,362,300；第 2–6 步耗时 2.83–6.54 秒。8 个 rank 的运行记录均显示
同一 task、随机初始化、每卡 76,800 帧。TensorBoard 与离线 W&B 正常启动。
这些是正式任务的启动记录，本次没有另行运行 smoke 或测试任务。
新申请不传 `--nodelist` 或 `-w`，保持单 task、8 NPU、80 CPU、480 GiB，
训练命令、配置和输出目录与原申请相同。实际节点由调度器决定。
当前任务信息以输出目录 `job.json` 为准。

查看新任务状态及启动日志：

```bash
vc list -j job-179161630222161076953-guxiaoyu
vc logs -t job-179161630222161076953-guxiaoyu-master-0 -l 80
```
