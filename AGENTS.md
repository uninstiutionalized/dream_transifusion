# AGENTS.md

## 项目范围

本仓库是 Dream-GSR 从 A 卡/CUDA 环境迁移到昇腾 Ascend 910B4 的版本。主要链路为：

1. Dream-7B/语义模块产生语音语义表示；
2. SenSE CFM 在 Mel 空间执行条件流匹配，完成 noisy Mel 到 clean Mel 的增强；
3. 声码器和评测脚本将增强 Mel 还原为音频并计算 DNSMOS、NISQA、UTMOS、说话人相似度和 ASR 指标。

CFM 的输入同时涉及 S3 tokenizer 语义 token、Whisper/文本条件以及 24 kHz Mel。修改输入或条件分支时，必须明确区分冷启动 CFM、legacy-input 热启动 Bridge、新 Bridge 架构和热启动 CFM，不能覆盖原有配置。

当前Native/CTC连续条件CFM的代码包为`enhance_joint_cfm/`；新代码和启动命令使用该名称。`enhance_transfusion`仅为历史兼容符号链接。LongCat rate-matched实验已按用户要求退役，不重新加入活动配置或历史补测清单。目录说明见[docs/CODE_LAYOUT.md](docs/CODE_LAYOUT.md)。

## Ascend 运行约束

- 当前硬件是 Ascend 910B4，CANN 8.2.RC1，PyTorch 2.6，`torch_npu` 2.6。
- 节点之间没有可用的机器间通信。禁止把分布式任务拆成多个跨节点 VC task；跨节点 HCCL 会在初始化或 barrier 阶段失败/卡死。
- 单机多卡必须使用一个 VC task：`--num-task 1 --gpu-per-task N`，然后在容器内使用 `accelerate launch --num_processes N`。
- 默认不指定固定节点，不传 `--nodelist` 或 `-w`，由调度器自动分配。单机八卡使用 `--num-task 1 --gpu-per-task 8`；其他卡数同理。只有用户明确要求固定节点时才增加节点限制。提交后确认 task 的 NPU 数量为 N，启动后确认所有 rank 位于同一节点。
- VC 不要手动设置 `ASCEND_VISIBLE_DEVICES`；VC 会分配逻辑设备。不要使用 CUDA 的 `--gpus` 或固定物理卡号。
- 训练前 source `/usr/local/Ascend/ascend-toolkit/set_env.sh`。
- 推荐每张 NPU 4 个 CPU 线程：`CFM_CPU_THREADS=4`，同时限制 OMP/MKL/OpenBLAS 线程，避免 CPU 争抢。

## VC 镜像

- 训练、CFM、Bridge、推理：
  `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`
- ESPnet/ASR 和说话人相似度：
  `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`
- DNSMOS 和完整质量评测：
  `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`

旧 CUDA/A 卡镜像和 `eval-ascend-cann8.2-ort121` 不用于新任务。镜像细节见 [docker/README.ascend.md](docker/README.ascend.md)。

## 路径约定

宿主机项目根目录：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr
```

宿主机数据、checkpoint 和代码根：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset
/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code
```

URGENT 2026 nonblind 推理数据固定使用：
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
该目录包含 1023 条 `fileid_*.flac`，历史 A800 CFM 评测也使用此目录；不要使用旧的
`/hpc_stor03/...` 路径。

VC 任务应显式挂载用户 home，并在容器内保持同一个绝对路径：

```text
--volume /aistor/sjtu/hpc_stor01/home/chenguanyu:/aistor/sjtu/hpc_stor01/home/chenguanyu
```

评测和训练命令统一使用 `/aistor/sjtu/hpc_stor01/home/chenguanyu/...`。不要把本次项目
目录临时映射成 `/workspace/...` 或 `/workspace/home/CGY_WORK`，除非先用单任务 smoke
确认目标目录确实存在；本服务器的评测镜像默认不提供这些映射。不要恢复旧的
`/hpc_stor03/sjtu_home/...` 路径。

## 文档归档约定

- 根目录只保留入口文档 `README.md` 和本约束文件 `AGENTS.md`，不要在根目录新增项目说明或实验结果 Markdown。
- 项目说明、数据集/路径、模型下载、指标、退化策略和工程问题记录统一放在 `docs/`。
- 实验登记、训练配置记录、checkpoint 进度、推理输出和评测结果统一放在 `experiment_docs/`。
- Docker、评测子系统等组件的专属说明可以继续放在对应目录，例如 `docker/README.ascend.md`、`evaluation/README.md` 和 `online_degrade_pairs/README.md`。
- 新增或移动文档后必须同步修复引用：根目录引用使用 `docs/...` 或 `experiment_docs/...`；实验文档引用项目说明使用 `../docs/...`。
- 实验结果文档应注明数据集、输入/输出路径、checkpoint、训练配置、采样步数和指标文件位置，不能只写结论。

## VC 评测启动模板

URGENT 质量评测使用 `eval-ascend-cann8.2-v2` 镜像、单任务单 NPU。提交前先检查
容器路径和输入目录，确认 `vc logs` 中出现 `[DNSMOS]` 后再批量提交：

```bash
HOST_HOME=/aistor/sjtu/hpc_stor01/home/chenguanyu
WORKDIR=$HOST_HOME/CGY_WORK/code/dream-gsr
WAVDIR=$WORKDIR/runs/inference_urgent26_nonblind_a800_cfm_steps8

vc submit \
  --image hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2 \
  --partition pdgpu-sjtu-ai \
  --job quality-path-smoke \
  --num-task 1 --cpu-per-task 8 --mem-per-task 48G --gpu-per-task 1 \
  --volume "$HOST_HOME:$HOST_HOME" \
  --cmd "source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    cd $WORKDIR && test -d $WAVDIR && test -f scripts/eval_quality_ascend.py && \
    python -c 'import torch; import torch_npu; print(torch.npu.is_available())'"
```

实际质量评测在同一模板上运行 `python scripts/eval_quality_ascend.py`，输出写入
`<推理目录>/eval_ascend/`。每个评测 job 都要记录 parent job ID，并用
`vc logs --task JOB_ID-master-0` 检查路径、DNSMOS、UTMOS、NISQA 三个阶段；路径错误
通常会在启动后数秒内以 `cd: ... No such file or directory` 暴露。

## 训练配置

- 冷启动 CFM：`configs/sense_cfm_ascend/coldstart_cfm_20000_8npu.yaml`
- 冷启动 Bridge：`configs/sense_cfm_ascend/coldstart_bridge_20000_8npu.yaml`
- 保持原始 CFM 架构、使用 noisy Mel 起点并将 legacy noisy condition 置零：
  `configs/sense_cfm_ascend/legacy_input_hotstart_20000_b16_4npu.yaml`
- 保持原始 CFM 条件逻辑、从预训练 CFM 权重热启动：
  `configs/sense_cfm_ascend/hotstart_cfm_20000_b16_4npu.yaml`

单机 4 卡 batch 16 的期望 world size 是 4；若复用 8 卡配置，必须传 `--allow-world-size-mismatch`，并确认实际 global batch 是配置中的单卡 batch 乘以 4。

## Checkpoint 续训

`auto_resume: true` 会优先加载 `model_last.pt`。保存过程中被终止可能留下不完整的 `model_last.pt`，应保留原文件并改名，再使用完整的 `model_<update>.pt`。

大 checkpoint 不要让多个 rank 同时从 NFS 读取。提交任务前先复制到节点本地磁盘，例如：

```bash
cp runs/.../model_10000.pt /tmp/cfm_model_10000.pt
export CFM_RESUME_CHECKPOINT=/tmp/cfm_model_10000.pt
```

`SenSE/src/sense/model/trainer_cfm.py` 已支持 `CFM_RESUME_CHECKPOINT`。这不是共享内存问题；当前节点 `/dev/shm` 通常只有 8 GB，主要问题是 NFS 并行读取大 zip checkpoint 的可靠性。

## 频谱和设备放置

- Mel/STFT 的必要 DSP 前端按 `ascend-spectral-placement` 规范处理；CANN 8.2 上复杂 STFT 的部分操作可能需要 CPU 回退。
- 只将必要的 Mel/特征结果传到 NPU；S3/Whisper/语义编码、可训练投影层、CFM forward/backward 必须保持在 NPU。
- 不要因为 STFT 或 Mel 的单个算子限制而把整个模型或 encoder 放到 CPU。
- 任何涉及 STFT、Mel、Whisper、S3 tokenizer 的迁移都要检查设备、dtype、传输耗时和 NPU 利用率。

## 日志、TensorBoard 和验证

### 固定 URGENT200 生成验证

- 所有项目自有正式训练入口每 10000 个累计 optimizer updates 保存不可变编号 checkpoint，并发布 URGENT200 验证请求；禁止只计算 teacher-conditioned loss 代替完整生成。
- 固定清单为 `configs/evaluation/urgent200_manifest.json`，公共策略为 `configs/evaluation/urgent200.json`。统一计算完整 DNSMOS、NISQA、CAcc/WER/CER；写入 TensorBoard 与可导入 W&B 的结构化记录。
- 使用 `urgent_validation` 的本地异步消费者，检查实际评分状态，不能把排队称为完成。清单、条件来源、采样与幅度协议必须固定并登记；这200条作为监控集，完整URGENT结果要注明包含监控子集。
- 接入、运行、历史补测及模型协议详见 [docs/URGENT200_VALIDATION.md](docs/URGENT200_VALIDATION.md)。

### W&B 实验记录（默认要求）

- 所有新的训练、推理和评测实验默认启用 W&B；训练命令必须使用 `--report-to wandb`，禁止使用 `--report-to none`。
- 网络不可用时使用 `--wandb-mode offline` 保留本地 W&B run，之后再同步；不能因为网络问题关闭记录。
- 每次实验使用唯一 run name，并在 `experiment_docs/` 登记 W&B 配置、VC job ID、输出目录和最终指标。Dream DLM 至少记录 `train/token_acc`（top-1）和 `train/top5_acc`（top-5）。

### TensorBoard 实验记录（必须）

- 所有新训练和续训必须同时生成 TensorBoard event 文件，保留 W&B 记录。用户优先使用原生 TensorBoard 查看训练曲线；具体展示方式见 [docs/TENSORBOARD.md](docs/TENSORBOARD.md)。
- 在 `<训练输出目录>/tensorboard/`（分阶段可放在 `stage*/tensorboard/`）记录每次 optimizer update 的原始 loss 和各参数组学习率；按实际训练分支记录 CFM loss、条件保留/丢弃 loss、semantic CE、token accuracy 等。不用预先平均后的曲线替代逐步记录，不为冻结或不存在的分支填充零指标。
- 横轴使用实际累计 update，20k＋40k 的第二阶段接续至累计 60k，续训不能从 0 重新计数。分布式训练由主进程写入，定期 flush；保留原始 event 文件。
- 提交前确认运行环境能导入 `SummaryWriter`；缺少 TensorBoard 时安装兼容依赖，禁止静默禁用 writer 后继续正式训练。启动后确认 event 文件存在且能读出非空的 loss、学习率标量，并在 `experiment_docs/` 登记 logdir、查看方式及最后核验步数；此检查不要求额外提交 NPU 测试任务。
- 默认通过 VS Code/SSH 转发服务器 `6006` 端口访问 `http://127.0.0.1:6006/#scalars`，日常展示使用 `--samples_per_plugin scalars=2000`，另在 `6007` 保留完整逐步入口（本次 `scalars=100000`）。采样仅用于展示，训练 event 必须完整逐步保存；缩放采样视图不会自动补齐所有步骤。注明实时原始日志或导出快照：静态快照可用 `--reload_interval 0`，实时日志须使用正数刷新间隔。TensorBoard 2.21 不能用 `scalars=0` 表达全部点。

### 实验提交前参数告知

- 每次提交训练或推理/评测任务前，必须先向用户报告实际使用的**学习率**、**warmup step** 和**条件丢弃概率**（`cond_drop_prob`）；读取最终生效的配置和命令行覆盖值，不能凭实验名称猜测。
- 推理还必须报告实际使用的 `cfg_strength`，包括其是否被命令行覆盖；纯训练任务注明 `cfg_strength` 不适用。若某一项不适用或无法确认，明确标注，不得省略或虚构。
- 同时说明初始化 checkpoint、单卡 batch、NPU 数量、目标步数及新输出目录；提交后登记实际 job ID 和状态到 `experiment_docs/`。

重点日志标记包括：

```text
CFM_DATA_READY
CFM_DATALOADER_PREPARE_END
CFM_RESUME_LOAD_END
CFM_TRAINING_SETUP
CFM_STEP
```

提交多卡任务后检查所有 task/进程是否在同一节点，并查看 master 和 rank 日志确认正常启动。是否运行单 NPU 或单机 4 卡 smoke，应根据改动风险、已有验证证据和用户要求决定，不作为每次提交的强制前置步骤。复用已运行的训练实现、仅增加数据消融配置时，可以直接提交正式任务；用户明确要求本次不做验证时，不额外运行 smoke 或测试任务。

## 代码修改原则

- 新实验优先新增配置，保持冷启动 CFM、冷启动 Bridge 和两种热启动配置可复现。
- 不删除 checkpoint、数据或 runs 输出；清理镜像前确认没有运行任务依赖它。
- 使用 `apply_patch` 修改代码和文档，保留用户已有改动。
- 训练、推理和评测结果应写入 `runs/` 或明确的输出目录，并在交接时记录 job ID、镜像、节点、NPU 数量、batch size、checkpoint 和 update。
