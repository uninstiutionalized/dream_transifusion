# SenSE Base CFM 在线训练

这套入口用 Emilia clean speech 在线生成 degraded speech，再从 clean speech 提取
S3-v1 语义 token、从成对音频提取 BigVGAN Mel，训练仓库原有的 `CFM` / `DiT`。
不需要事先生成带噪 WAV、Mel 或 token，也不依赖第一阶段 SASLM 的预测。

论文：[SenSE: Semantic-Aware High-Fidelity Universal Speech Enhancement](https://arxiv.org/abs/2509.24708)。
参考作者公开仓库 main `5b2464e65154c4702d82253f31449250e44aa1f3`。
训练入口是 `src/sense/train/train_cfm_paper.py`。论文预算配置为
`src/sense/configs/SenSE_CFM_Paper_Online.yaml`；当前正式实验使用
`src/sense/configs/SenSE_CFM_Online_4x.yaml`，两者区别如下。

| 项目 | 论文预算配置 | 当前正式 4 倍 batch 实验 |
| --- | ---: | ---: |
| 全局 Mel 帧预算 | 153,600 | 614,400 |
| 8 卡每卡帧预算 | 19,200 | 76,800 |
| 每卡最多样本数 | 32 | 128 |
| optimizer updates | 350,000 | 87,500 |
| warmup updates | 20,000 | 5,000 |
| peak learning rate | 7.5e-5 | 7.5e-5 |
| 时长分组批次数/轮 | 429,305 | 104,991 |

当前实验目录为 `runs/cfm_emilia_4x_8npu_20261008/`，任务 ID 为
`job-179143244568023788761-chenguanyu`，2026-10-08 从零开始训练。
查看进度以 `metrics.jsonl` 和调度器状态为准；尚未完成整轮实验，也未验证论文增强指标。
运行日志、离线 W&B 和续训命令见下方“正式 8 卡训练与本地 W&B 记录”。
推理使用 [推理指南](../src/sense/infer/REAMD.md)；历史验证证据见
[验证记录](cfm_validation.md)。

## 配方与来源

| 项目 | 论文预算配置 / 共用处理 | 依据 |
| --- | --- | --- |
| CFM Base | DiT dim 1024，22 层，16 heads，从头训练 | 附录 B.1 |
| 更新次数 | 350,000 optimizer updates | 附录 B.1 |
| Batch | 全局 153,600 Mel 帧预算，8 卡时每卡 19,200 | 附录 B.1 + 原仓库帧批处理 |
| 优化器 | AdamW，peak LR 7.5e-5，20K linear warmup，再 linear decay | 附录 B.1 |
| 音频 | 单声道 24 kHz；100-bin BigVGAN Mel，FFT/window 1024，hop 256 | 论文 + 原仓库 Base 配置 |
| 语义条件 | clean speech → 16 kHz → frozen S3-v1，50 Hz / 4096 codes | 论文 + 原仓库 |
| 混响 | p=0.5，RIR 卷积 | 附录 B.2 / 表 4 |
| 削波 | p=0.25，阈值 U[0.05,0.9] | 附录 B.2 / 表 4 |
| 限带 | p=0.5，下采样到 {2k,4k,8k,16k,22.05k} 再上采样回 24k | 附录 B.2 / 表 4 |
| 加噪 | **p=0.9**，SNR U[-10,10] dB | 用户确认采用表 4；附录正文的 0.5 与表冲突 |
| 噪声清单 | **标签 + VAD 人声过滤版本，161.1216 h** | 用户明确选择；该额外过滤并非论文规定 |

上述四种退化按“混响 → 削波 → 限带 → 加噪”串联，各自独立做 Bernoulli 抽样。
噪声过长时随机截取，过短时重复，以**整段**功率计算 SNR。RIR 对齐采用公开
`dataset.py:add_reverberation_v2`：从主峰前 1 ms 开始截取，湿声归一到峰值 0.5。
最后 clean/degraded 使用同一个归一系数与 U[0.3,1] 幅度系数，来自原仓库的
`random_amplitude_scaling`。清音目标不加入混响、削波、限带或噪声。

CFM 继续调用原仓库损失：Gaussian x0 → clean Mel x1，uniform t，目标速度 x1-x0，
只在 clean masked spans 上计算 MSE。沿用原代码 clean mask [0.7,1.0]、
noisy mask [0.5,1.0]、audio drop 0.5、全部条件 drop 0.2。
没有套用 enhancement FT 中禁用 reference/noisy mask 的配置。

### CFG 训练条件与推理强度

CFM 的三个条件分别为被遮盖后的 clean Mel、被遮盖后的 degraded Mel，以及从完整
clean speech 提取的 GT S3 token。GT 是干净音频的编码，不是人工文本，也不是 SASLM
预测结果。原作者代码的条件丢弃按每个 rank 的每个 batch 抽样，分布为：

| 实际分支 | 概率 | 条件 |
| --- | ---: | --- |
| 无条件 | 20% | clean/degraded Mel 置零，token 替换为 filler/null |
| 无 clean 上下文 | 40% | 丢弃 clean Mel，保留 masked degraded Mel 和 GT token |
| 全部条件保留 | 40% | 保留两路 masked Mel 和 GT token |

`cond_drop_prob=0.2` 控制第一行，余下 80% 再由 `audio_drop_prob=0.5` 控制 clean
上下文是否保留。因此 clean 条件总丢弃率为 60%，token 和 degraded 条件的整路丢弃率
均为 20%。`text_drop_prob`、`noisy_audio_drop_prob` 的独立随机丢弃在公开代码中未启用。
这些精确概率来自源码，论文正文没有逐项给出，不能标注为表 4 参数。

时间遮盖与整路丢弃是两个机制：clean 遮盖比例 U[0.7,1.0]，degraded 遮盖比例
U[0.5,1.0]；loss 仅计算 clean 遮盖的有效帧。推理时使用
`v = v_cond + cfg_strength * (v_cond - v_uncond)`，默认 `cfg_strength=0.5`。
该强度在推理时使用，不作为训练 loss 的系数。无需另训一套模型，也不需要在每个
训练 batch 上做条件/无条件两次前向。

论文未给出而沿用源码的数值还包括：ff_mult=2、text_dim=512、4 层 token convolution、
DiT dropout=0.1、AdamW betas=(0.9,0.999)、eps=1e-8、weight_decay=0.01、
gradient clipping=1、`ema_pytorch.EMA` 默认策略、max_samples=32。
本机运行使用 BF16 autocast 和 activation checkpointing；前端保留 FP32，S3 冻结。

在线实现的明确选择：每轮遍历全部 utterance，不额外平衡 EN/ZH；三套噪声合并后
均匀抽取文件；少于 0.4 秒的记录不入索引，超过 30 秒的记录随机裁到 30 秒。
论文未公开精确的采样权重、滤波器和文件清单，因此不能声称逐样本重现作者训练集。
当前默认 `batch.sampling=duration`：按裁剪后的时长在全量 clean 清单上排序，依次按
每卡帧预算和 `max_samples`（基线 32，当前实验 128）组 batch，然后每轮打乱 batch
顺序，与原仓库的分组思路一致。同一 batch 内时长接近，减少 padding。帧预算均指有效长度之和，并非
padded 长度；短音频 batch 可能先达到条数上限，所以并不保证每批填满帧预算。

每一轮各样本恰好出现一次。打乱后的批次在各 rank 间交错分配，各 rank 使用不同的
batch；轮尾不足 world size 时继续接下一轮，不为对齐卡数而额外丢弃或复制样本。
每轮重新打乱批次顺序，并为每条音频生成新退化种子。同长度分组不固定噪声或 RIR。
恢复通过 `microbatch * world_size + rank` 找到批次序号，再计算所在轮次和轮内位置。
改变 DataLoader worker 数或预取顺序不会改变批次及其退化。

首轮自动生成 `prepared/paper_cfm/duration_batches/<fingerprint>/` 缓存，仅保存排序
后的样本序号、批次边界和元数据，用 mmap 在进程间共享。基线 8 卡配置对应
429,305 个 batch/轮，当前 4 倍配置对应 104,991 个 batch/轮。缓存签名包括时长文件
内容哈希、清单哈希和分组参数；内容变化会生成新缓存。不会重新扫描音频头，
也不会在每个 worker 中复制全量路径或排序。

旧的有放回随机流保留为 `batch.sampling=random`，用于对照。切换采样策略会改变训练
序列，不能使用新默认配置直接续训旧随机采样 checkpoint；如需续训旧 checkpoint，
使用它自己的 `resolved_config.yaml`（缺少 sampling 字段时沿用旧随机逻辑）。

## 本地数据

根目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005`。

| 来源 | 文件数 | 小时 |
| --- | ---: | ---: |
| Emilia EN/ZH（DNSMOS > 3.40） | 8,193,715 | 22,819.28 |
| DNS noise，标签 + VAD 过滤 | 54,341 | 150.8326 |
| DEMAND，标签 + VAD 过滤 | 96 | 8.0001 |
| ESC-50，标签 + VAD 过滤 | 1,648 | 2.2889 |
| OpenSLR26/28 RIR | 60,248 | — |

全部 56,085 个入选噪声和 60,248 个 RIR 的路径、非空状态已复核。
Emilia 复用此前完整审计与校正后的时长索引。本地噪声总量为 161.1216 小时，
原始未过滤清单也只有约 203.91 小时，均不能当作论文宣称的约 700 小时。

`prepared/paper_cfm/data.json` 是实际训练清单。路径字节、uint64 offsets 和 float64
时长用 mmap 共享，每个 rank/worker 无需装载 819 万个 Python 字符串。
清单保留源文件及其 SHA-256。原始音频与原有清单不被重写。

首次重建索引（当前已完成，不用重复执行）：

```bash
python scripts/prepare_cfm_paper_data.py \
  --root /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005 \
  --filtered-noise ../dream-gsr/runs/nonvocal_noise_final_20261008
```

## 论文预算配置的启动与恢复

在已分配的单机 8 卡容器中，下面命令从头训练到 350K 更新：

```bash
CFM_PROCESSES=8 bash scripts/launch_cfm_paper.sh \
  --output runs/cfm_paper_full
```

本服务器使用 `vc`，所有卡必须在**同一个 task / 同一节点**，由容器内 Accelerate 启动进程。
先用 `vc info` 和 `vc list --show-all` 确认资源。示例节点需换成有 8 卡空闲的节点：

```bash
vc submit \
  --image hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6 \
  --partition pdgpu-sjtu-ai --job sense-paper-cfm \
  --num-task 1 --gpu-per-task 8 --cpu-per-task 80 --mem-per-task 480G \
  --nodelist szaic-mlops-npu-0004 \
  --volume /aistor/sjtu/hpc_stor01/home/chenguanyu:/aistor/sjtu/hpc_stor01/home/chenguanyu \
  --cmd 'cd /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/SenSE && CFM_PROCESSES=8 bash scripts/launch_cfm_paper.sh --output runs/cfm_paper_full > runs/cfm_paper_full.log 2>&1'
```

启动脚本加载 CANN 环境并**保留**其 `PYTHONPATH`。不得硬编码 `ASCEND_VISIBLE_DEVICES`。
4 卡运行可设置 `CFM_PROCESSES=4` 和 `--set optim.accumulation=2`，每卡每个 microbatch
仍为 19,200 帧，全局预算仍为 153,600；正式推荐已验证的 8 卡方式。

恢复时保持原训练参数、world size 和 accumulation：

```bash
CFM_PROCESSES=8 bash scripts/launch_cfm_paper.sh \
  --output runs/cfm_paper_full \
  --resume runs/cfm_paper_full/model_last.pt
```

每 5K 更新原子保存模型、优化器、EMA、更新数、各 rank 的 Python/NumPy/CPU/NPU RNG
和配置签名；默认保留最近两个 checkpoint，`model_last.pt` 为指向最新文件的软链接。
恢复直接根据 update/rank/seed 寻址下一批次，不重放历史 DataLoader，不受预取顺序影响。
改变训练配方、数据描述符、分组缓存签名或 world size 会拒绝恢复；worker 数和保存频率可以改变。
`--stop-after-updates N` 是**绝对更新数上限**，不会把 350K LR schedule 改为 N 步。
新入口的 checkpoint 应由本入口恢复；其中模型/EMA 字段仍兼容项目的推理权重读取。

运行输出：`resolved_config.yaml`、`runtime_rank*.json`、`metrics.jsonl`、
`pairs_rank*.jsonl` 和 checkpoint。每次启动默认记录前两步每条样本的 clean/noise/RIR
路径、随机种子、裁剪位置、SNR、限带采样率和 Mel/token 长度，便于核对在线合成。
`metrics.jsonl` 另记录 `padded_frames`（实际张量包含 padding 的总帧数）和
`padding_fraction`（其中补零位置占比），可直接观察时长分组的效果。

## 验证

已完成 CPU 信号/采样测试、NPU 前端数值对照、单卡/8 卡训练、断点恢复、时长分组、
4 倍 batch 显存压测、本地 W&B 与线程/设备性能审计。完整命令、任务 ID、数值和
适用范围集中保存在 [验证记录](cfm_validation.md)。

## 4 倍 batch / 1⁄4 更新数实验

独立配置 `src/sense/configs/SenSE_CFM_Online_4x.yaml` 将全局帧预算从 153,600 提高到
614,400；8 卡每卡从 19,200 提高到 76,800。`max_samples` 从 32 同步提高到 128，
避免短音频批次仍被原有条数上限限制。更新数从 350K 缩到 87,500，warmup 从 20K
同比缩到 5K，峰值 LR 仍为 7.5e-5，之后线性衰减；`accumulation=1`。
这改变了优化器更新频率和梯度统计，不能保证与原配方收敛等价。

从头启动完整 87,500 步训练，输出到一个新的实验目录：

```bash
CFM_PROCESSES=8 bash scripts/launch_cfm_paper.sh \
  --config src/sense/configs/SenSE_CFM_Online_4x.yaml \
  --output runs/cfm_4x_full
```

压力测试使用同一个训练入口，加 `--stress-test --stop-after-updates 6`。它从全部真实
分组中选择 `B×T²` 最大、`B×T` 最大及条数最多的 batch，依次各训练两步，覆盖优化器
状态分配前后。8 卡时每张卡都处理同样的极端形状，分别使用不同退化种子；该重复
采样仅用于显存诊断，诊断 checkpoint 不允许直接作为普通随机批次训练的续训起点。
完整 CFM、S3、EMA、AdamW、BF16、activation checkpointing 和在线退化均保持启用。

```bash
CFM_PROCESSES=8 bash scripts/launch_cfm_paper.sh \
  --config src/sense/configs/SenSE_CFM_Online_4x.yaml \
  --output runs/cfm_4x_stress --stress-test --stop-after-updates 6 \
  --set runtime.trace_updates=6
```

`runtime.profile_memory=true` 会在每步重置 allocator 峰值并同步测量，记录每个 rank 的
`peak_allocated_bytes`、`peak_reserved_bytes`、步末设备剩余容量和总容量到
`memory_rank*.jsonl`。allocator allocated/reserved 不等于 `npu-smi` 中包含运行时、通信
等开销的整卡使用量，步末 free 也不代表峰值时的 free。
正常长训练可用 `--set runtime.profile_memory=false` 关闭逐步显存同步测量。

极端批次和普通变长批次均已完成短程显存验证，详情见 [4 倍 batch 压测](cfm_validation.md#4-倍-batch-显存压测)。

## 正式 8 卡训练与本地 W&B 记录

正式实验目录为 `runs/cfm_emilia_4x_8npu_20261008/`，从随机初始化开始，使用当前 Emilia
EN/ZH、过滤后 161.1216 小时噪声和 RIR。沿用 4 倍 batch 配方：全局 614,400 帧、
每卡 76,800 帧、87,500 次更新、5,000 次 warmup、峰值 LR 7.5e-5、加噪概率 90%。
每 5,000 步和最后一步保存一次完整 checkpoint，保留最近两个，`model_last.pt` 指向最新。

根据用户选择，`wandb.mode=offline`，不登录、不向服务器同步。W&B 仅由 rank 0 写入
实验目录下的 `wandb/offline-run-*/`；`wandb_run.json` 保存 run ID，断点续训复用 ID，
每次离线启动会有独立的本地记录段。`metrics.jsonl`、`memory_rank*.jsonl` 连续追加。
CFM 本身只有一个训练 loss，即被 mask 区域上的 flow-matching MSE，没有额外的 token
预测 loss。记录内容包括：

- `train/cfm_loss`、裁剪前 `train/grad_norm`、学习率和更新步数。
- 每步实际帧数、样本数、padding 比例、耗时、帧吞吐和对应音频小时数。
- 各 rank 的张量峰值、内存池保留峰值和步末设备空闲量，以及跨卡最大/最小值。
- 完整配置、模型参数量、数据文件数、设备与软件版本、最近 checkpoint 步数和路径。

`config.yaml`、`data_inventory.json`、`inventory_descriptors.json` 和带 SHA256 清单的
`source/` 保存本次实验配置、数据描述和代码。正式任务从该代码快照启动，避免后续
工作区编辑影响训练。具体调度任务 ID、节点、镜像、资源和提交命令记录在 `job.json`。
2026-10-08 提交的正式任务为 `job-179143244568023788761-chenguanyu`，单个 task 位于
`szaic-mlops-npu-0004`，申请 80 CPU / 480 GiB / 8 NPU，使用已验证的
`ascend-cfm-cann8.2-torch2.6` 镜像。此前新增监控验证任务
`job-179143216114659181449-chenguanyu` 完成 8 卡两步训练及恢复后的第三步，loss 和
梯度与未加监控的连续训练结果在 1e-6 相对容差内一致；两段本地 W&B 记录、各卡
显存日志和 checkpoint 均通过检查，详见 `runs/cfm_wandb_verify_20261008/validation.json`。

2026-10-08 额外完成设备和性能审计：正式容器平均使用 15.69 / 80 CPU 核、无新增
CPU 限流；独立 8 卡对照中每训练进程 2/1 线程分别平均 6.14/6.16 秒每步，未显示
线程争抢。主要设备放置、分段耗时与跨卡等待的证据见
`runs/cfm_performance_audit_20261008/audit.md` 和同目录 `summary.json`。

查看本地指标：

```bash
tail -n 5 runs/cfm_emilia_4x_8npu_20261008/metrics.jsonl
tail -n 30 runs/cfm_emilia_4x_8npu_20261008/train.log
```

在相同镜像、挂载和单机 8 卡分配内恢复：

```bash
bash runs/cfm_emilia_4x_8npu_20261008/run.sh \
  --resume /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/SenSE/runs/cfm_emilia_4x_8npu_20261008/model_last.pt
```
