# 2026-10-08 原始 CFM：Emilia + MLS，两阶段，8 NPU

用户授权：用当前新数据和 pipeline，单机 8 卡启动 CFM 训练，batch 尽量使用半卡以上显存，
累计训练音频量与 SenSE 相当，分 balanced/hard 两阶段；W&B 明确选择本地离线记录。
另将当前 Transfusion 新配置的推理窗口改为 30 秒，长音频使用 1 秒重叠；旧 checkpoint
保留保存时的设置，可显式传 `--chunk-seconds 30 --overlap-seconds 1`。

## 配方

新入口 `python -m enhance_cfm.train` 复用原有 SenSE `CFM`、`DiT` 和经过昇腾验证的
`PaperFrontend`。CFM Base 为 1024 dim / 22 layers / 16 heads，从随机权重开始，
BF16 + activation checkpointing。Gaussian noise → clean Mel，GT S3-v1 条件，
完整 noisy Mel 条件，clean Mel 全遮盖；`cond_drop_prob=0.2`，`audio_drop_prob=0`，
不另遮盖 noisy Mel。此为本地纯增强课程，不宣称与 SenSE 原始训练条件配方完全相同。
CFM 只有 FM MSE，不训练 SASLM/NTP。推理 CFG=0.5、8 Euler 步，训练不适用 CFG strength。

数据为 `configs/data/emilia_mls_ovrl340_duration_lang721.yaml`：8,942,841 条 Emilia+MLS，
25,288.681410 原始小时，原始时长 0.5–30 秒，DNSMOS OVRL>3.40。
英/中/其它按条数概率 7:2:1，组内文件等概率有放回；噪声和 RIR 沿用当前清单。
使用旧 mixed-rate 加载器和 `AudioDegraderV2`，重采样到24kmono，最大训练长度30秒。
两阶段分别用 `v2_stage1_balanced.yaml` 和 `v2_stage2_hard.yaml`。

每个抽样窗口65536条按时长排序，然后在每 rank 76800 padded Mel 帧、128条上限内组批、打乱批次。
用户进一步明确每卡76800帧为上限；解码后和Mel提取后均校验实际含padding帧数，不再扩大预算。
同一步各 rank 条数相同、长度相近。显式保存消费后的窗口/批次游标，
每条文件有独立 crop/退化种子，不依赖 worker 预取顺序。阶段切换停止旧 worker、
从同一消费游标建立新策略 DataLoader，防止旧阶段预取数据混入新阶段。
梯度按各 rank 有效帧数加权，避免长度差异导致简单 rank 平均偏置。

## 训练量和学习率

SenSE CFM **名义预算**：350000 × 153600 = **53,760,000,000 Mel 帧**，
按24k/256折合 **159,288.888889累计音频小时**。来源为 SenSE CFM 350k训练计划和
Base配置每卡19200帧、8卡153600帧。论文运行实际未装满/含padding的总量无法由此精确还原。

用户要求把步数凑整，最终采用**30000 + 60000 = 90000步**，按update数切阶段和结束。
有效帧和小时持续记录，不再作为停止条件。这比较的是音频曝光预算，不保证收敛或墙钟时长相同。

| 阶段 | 本阶段步数 | 累计结束update | 峰值 LR | warmup steps |
| --- | ---: | ---: | ---: | ---: |
| balanced | 30000 | 30000 | 7.5e-5 | 5000 |
| hard | 60000 | 90000 | 1.5e-5 | 0 |

按阶段update进度线性衰减至峰值的0.1；切阶段保留模型、AdamW、EMA。
AdamW betas=.9/.999、weight_decay=.01、eps=1e-8，clip norm=1。
用1,048,576次真实时长索引抽样估算，平均global有效帧580,364，
90k步预计**52,232,775,136有效帧 / 154,763.778小时**，为上述SenSE名义预算的
**97.1592%，少2.8408%（约4525小时）**。如果按每步填满614400帧的上限计算，则是
SenSE名义预算的102.8571%；实际应看有效帧计数。原先精确帧预算对应约92632步，已按用户要求取整。
W&B显示阶段、update和累计小时。索引抽样语言计数
en734086/zh209611/other104879，估算padding约1.64%（含metadata误差余量）。

## 测试和任务

主机6项采样/帧预算/语言比例/跨rank/跨窗口恢复/停止派单/两类LR调度测试通过。
训练镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`，
partition `pdgpu-sjtu-ai`，固定 `szaic-mlops-npu-0005`，同绝对路径home挂载。
每 rank 4 CPU线程，4个单线程spawn workers（早期容量测试为2个）。

| Parent job ID | 资源 | 输出 | 状态 |
| --- | --- | --- | --- |
| `job-179143813165533815591-chenguanyu` | 单task，1 NPU，12 CPU，96G | `runs/cfm_curriculum_capacity_20261008/` | Error：首步更新成功后追踪日志中的padding_mask Tensor不能JSON序列化；已修复，非OOM |
| `job-179143856136650049833-chenguanyu` | 单task，1 NPU，12 CPU，96G | `runs/cfm_curriculum_capacity_20261008_v2/` | 6步及两阶段切换、model_6.pt保存成功；退出时预取worker abort，已改为停止派单后排空队列 |
| `job-179143872384025916946-chenguanyu` | 单task，1 NPU，12 CPU，96G | `runs/cfm_curriculum_capacity_102400_20261008/` | Error：102400帧的30秒极端batch在attention额外申请21.06GiB时OOM，不采用 |
| `job-179143897224561983394-chenguanyu` | 单task，1 NPU，12 CPU，96G | `runs/cfm_curriculum_shutdown_20261008/` | Completed：两阶段4步、model_4.pt、worker正常退出；verification.json通过 |
| `job-179143925869310673393-chenguanyu` | 单task，4 NPU，40 CPU，256G | `runs/cfm_curriculum_4npu_smoke_20261008/` | 首步模型更新通过，日志汇总触发HCCL不支持Double；改为Float32。已停止/删除job，未进行续训测试 |
| `job-179143952349595617024-chenguanyu` | 单task，8 NPU，80 CPU，480G | 原`runs/cfm_emilia_mls_lang721_two_stage_8npu_20261008/` | 根据用户取整要求在训练更新前停止，由下一项替代 |
| `job-179143974019750393898-chenguanyu` | 单task，8 NPU，80 CPU，480G | `runs/cfm_emilia_mls_lang721_30k60k_8npu_20261008/` | Running：最终正式任务，随机初始化，无resume，30000+60000步；已确认update22正常 |

用户明确要求删除smoke结果：前五个smoke目录及checkpoint、W&B、日志、代码快照已永久删除，
约22GB；上表仅保留测试经过。未运行的中间准备快照也已清理。正式任务不加载smoke权重，
启动命令以`env -u CFM_RESUME_CHECKPOINT`清除恢复路径，不传`--resume`。

task ID为parent加`-master-0`。单卡测试使用相同76800帧/128条预算，前3步balanced、后3步hard；
Stage1首步实际LR=1.875e-9，Stage2约1.5e-5；这是早期单卡帧调度诊断设置。
最终正式8卡任务首步LR=1.5e-8，stage1第5000步达到7.5e-5。
每次运行将代码、数据配方、退化策略快照到 `<输出>/source/` 并记录SHA256，
从快照启动，原有训练任务和旧配置不变。

输出包括 `config.yaml`、`resolved_config.yaml`、`runtime_rankN.json`、
`devices_rankN.json`、`pairs_rankN.jsonl`、`metrics.jsonl`、`memory_rankN.jsonl`、
`wandb/offline-run-*/`、`wandb_run.json`、`tensorboard/` 和完整 `model_<update>.pt`。
每2500步、阶段边界、结束时保存，`model_last.pt`原子切换至最新完整checkpoint；不删除历史checkpoint。
当前为训练任务，没有推理音频/增强指标结果。

### 正式8卡启动验证

实际task为`job-179143974019750393898-chenguanyu-master-0`，调度确认同一节点0005、8 NPUs。
8份runtime/device审计均显示start_update=0、initialization=random CFM/DiT，CFM/S3/DSP、
特征张量及梯度在对应npu:0–7。离线W&B run ID为`4b264d49`，project为`Dream-GSR-CFM`。
CFM随机初始化；冻结的S3-v1 tokenizer使用固定预训练编码权重生成语义目标，不是CFM热启动。

`verification.json`在update11检查通过：8个rank、1744条真实追踪样本的文件路径/抽样种子/
消费游标匹配；stage1有效帧6,410,907；每卡含padding帧数均不超过76800；loss/梯度有限。
之后已观察到update22、12,476,336有效帧、36.9669累计音频小时，loss=40.8541。
第2–13步耗时中位数**4.39s/步**、范围3.10–5.63s；rank0数据等待中位数0.069s。
首步含编译/初始化29.52s。这是stage1启动区间数据，不代表整个训练或stage2的稳定吞吐。
前6步8卡实际峰值分配15.59–27.92GiB、缓存预留21.60–32.41GiB；动态长度会改变显存。
此前单卡30秒容量验证实际峰值34.63GiB、预留47.02GiB；102400帧曾OOM，正式上限固定76800。

生产启动命令（VC task内，不传resume或stop-after-updates）：

```bash
env -u CFM_RESUME_CHECKPOINT bash \
  /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/cfm_emilia_mls_lang721_30k60k_8npu_20261008/source/enhance_cfm/launch.sh \
  /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/cfm_emilia_mls_lang721_30k60k_8npu_20261008
```

## 复现与续训

先从仓库根目录冻结一次新运行（输出目录必须不存在），再在VC单task内执行快照中的入口：

```bash
python scripts/prepare_cfm_curriculum_run.py --output runs/NEW_RUN
bash /absolute/path/to/NEW_RUN/source/enhance_cfm/launch.sh /absolute/path/to/NEW_RUN
```

启动脚本从该运行的config读取world size，并固定单机accelerate启动，保存train.log与每30秒
一次npu-smi记录；不会覆盖旧运行的source。生产不传诊断性的stop-after-updates或stress。
续训使用同一个快照和config，先在VC容器中单次复制完整checkpoint，再由全部rank加载：

```bash
cp /absolute/path/to/NEW_RUN/model_2500.pt /tmp/cfm_resume_2500.pt
export CFM_RESUME_CHECKPOINT=/tmp/cfm_resume_2500.pt
bash /absolute/path/to/NEW_RUN/source/enhance_cfm/launch.sh /absolute/path/to/NEW_RUN \
  --resume /absolute/path/to/NEW_RUN/model_2500.pt
```

`python scripts/verify_cfm_curriculum.py runs/NEW_RUN`可在无torch的登录节点校验实际轨迹、
跨阶段/续训文件索引和种子、全rank设备、每卡实际padding帧上限、离线W&B及累计帧计数。
容量stress测试需加`--stress`；输出为运行目录下verification.json。
