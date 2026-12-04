# G2P prefix_pad：容器预处理与8卡20k＋40k训练

用户确认保留`prefix_pad`，不用forced alignment，训练配置为
[g2p_22x1024_10s_20k40k_8npu.yaml](../configs/sense_cfm_ascend/g2p_22x1024_10s_20k40k_8npu.yaml)。
下列相对路径均基于`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`。

## 生效参数与目录

| 项目 | 参数 |
|---|---|
| 初始化 / 主干 | 随机初始化，无checkpoint；22层、hidden1024、text512、4层文本ConvNeXt |
| 条件 | clean转录→Melo phone/tone/language ID→embedding→prefix_pad；另一侧noisy Mel |
| 数据 | Emilia原始完整0.5–10s，排除>10s，不随机裁剪；原合并噪声/RIR配方 |
| 训练预算 | 单节点8卡，每卡76800 Mel帧预算，最多128条；20k＋新增40k，累计60k |
| 学习率 / warmup | 7.5e-5→1.5e-5；5000→0 updates |
| CFG | cond_drop_prob=0.2，同时丢文本和noisy Mel；cfg_strength不适用于训练 |
| 验证 | 每10k URGENT200整句生成，8步、CFG0.5、token_and_noisy；不等同10s切块基线 |
| 日志 | 用户指定W&B关闭；TensorBoard每100步，JSONL每步 |
| 镜像 | hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6 |
| 本地预处理容器 | 6fe9680821f1；CPU计算，不占NPU |
| 完整分片缓存 | runs/g2p_emilia_container_20261203/；EN8、ZH8、DE2、FR4、JA2、KO4，共28逻辑分片；德语续接每片8个worker |
| 打包配方/统计 | runs/g2p_emilia_10s/{recipe.yaml,duration_index.json,summary.json} |
| 正式输出/控制状态 | runs/g2p_prefixpad_20k40k_8npu_20261203/；pipeline_state.json |
| TensorBoard | runs/g2p_prefixpad_20k40k_8npu_20261203/tensorboard/ |

启动时状态为全量CPU预处理，尚无正式训练job/checkpoint/评测指标。
控制器完成所有分片、核对6种语言成功率、检查缓存文件散列和验证缓存版本后才提交训练。
`pipeline_state.json`保存实际job ID和阶段；`submit.log`、`vc_status.log`、`startup.log`
分别保存提交、调度与启动证据。不能将`preparing`、`submitted`或`Pending`称为已训练。
单任务`--num-task 1 --gpu-per-task 8`，32 CPU、384G内存，无固定节点；挂载用户home同路径。

## 容器依赖修复

原本机CPU前端审计通过，但训练镜像没有`espeak-ng`，最初分语言容器预处理的德语
样本全部失败。发现后已停止该批6个进程；`runs/g2p_emilia_cache_{EN,ZH,DE,FR,JA,KO}`
是不完整中间结果，没有summary，不进入正式打包。新缓存独立写入上述container目录。

本服务器`docker exec -u 0`仍以普通用户运行，因此使用
[setup_g2p_container.py](../scripts/setup_g2p_container.py)在容器内下载并校验固定
Jammy arm64包，解包到`runs/melotts_phonemes_20261203/container_runtime/`。
eSpeak与本机均为1.50+dfsg-10ubuntu0.1；二进制、库和词典记录SHA256。
eSpeak 1.50对过长词典路径会错误回退至`/usr/lib`，启动shim在每个容器内建立短路径
`/tmp/g2p-espeak-<uid>-<hash>`。shim只对子进程加载其库，不覆盖训练Python/CANN依赖。

[g2p_python.sh](../scripts/g2p_python.sh)用于容器CPU预处理，加载既有固定Python依赖和离线字典。
正式训练使用镜像原Python，通过缓存ID训练，不在线G2P。VC启动也核验同一容器前端。
共享home挂载使运行目录在本地与VC中保持相同绝对路径，无须修改正在运行任务的镜像标签。

## 已完成检查

- 容器官方前端、德语扩展和分片覆盖：13 passed；`runs/melotts_phonemes_20261203/container_frontend_tests_final.log`。
- 502条原审计样本在容器重新提取，phone/tone/language ID、规范化文本和源版本逐项完全相同；
  `runs/melotts_phonemes_20261203/container_cache_parity.json`。包含中英德法日韩，仅作为检查，不用于训练。
- 安装日志：`runs/melotts_phonemes_20261203/container_setup.log`；运行库清单：`container_runtime/manifest.json`。
- 独立容器`d179461867ff`加载同一共享依赖并成功提取德语ID，源指纹一致；
  `runs/melotts_phonemes_20261203/second_container_check.log`。
- 分片及正式缓存拒绝检查4项通过；`runs/melotts_phonemes_20261203/container_packing_tests.log`。
- 带字节边界分片保留每条JSONL记录一次；正式打包拒绝缺片、重复片、元数据版本变化和不完整记录。
- 先前真实CFM梯度/CFG/EMA/8步采样5项CPU测试与共享回归20项检查见[G2P接入记录](G2P_CFM_INTEGRATION_20261203.md)。

## 启动控制器

已授权的完整流程由本机控制器启动容器内CPU任务；数据完成后调用VC，禁止提前占卡等待数据。
主命令如下，勿重复启动同一个输出目录：

```bash
python scripts/run_g2p_training_pipeline.py \
  --container 6fe9680821f1 \
  --output runs/g2p_prefixpad_20k40k_8npu_20261203 \
  --cache-root runs/g2p_emilia_container_20261203 \
  --submit-training
```

控制器使用文件锁、单次提交意图和源码指纹；提交状态不明时停止自动重试。
训练启动后检查8个rank同节点、首步loss和TensorBoard事件。最终条数/小时数以全量打包统计为准。

控制器已在本机后台启动，PID为`1239232`；28个容器CPU分片均已启动，六语种均出现成功样本。
截至启动核验时，日志累计扫描180500条、接受103707条；这是进度快照，不是最终数据规模。
当前处于`preparing`，尚无VC job。日志中的少量前端拒绝已抽查为tokenizer UNK等数据问题，
不再是缺少德语依赖；最终成功率和完整性检查通过后才提交训练。

## 德语并行续接（2026-12-03）

按用户要求停止原控制器和两个德语串行进程，保留原始缓存。新控制器PID为
`1312401`；其余26个已完成分片直接复用。德语保持原两个字节分区，每个分区使用
8个spawn worker，共16个CPU worker，只计算尚未持久化的样本。音素前端、
词表、幅度/时长约定与训练参数保持原配置。

新德语输出为：

- `runs/g2p_emilia_container_20261203/DE_00_resume_1796289373649260568`
- `runs/g2p_emilia_container_20261203/DE_01_resume_1796289373649260568`

读取旧缓存时按source_byte复用记录、核对文本/音频身份；中断留下的缺行重新计算，
不以最大偏移跳过缺行。新缓存重新统计全片行数、时长和源文件SHA256，正式打包仍检查
两个分片完整覆盖。旧缓存不改写；原状态、源码指纹已保存在正式输出目录的
`pipeline_state.before_resume_*.json`和`source_hashes.before_resume_*.json`。
本次审核允许变化的源码仅有prepare_melo_phonemes.py与run_g2p_training_pipeline.py。

验证：原有13项前端/分片测试通过；新增2项恢复测试通过，包含真实德语音频串行与
4进程续接的逐字节结果对比，并模拟中间缺行与末尾未完成写入。
日志：`runs/g2p_prefixpad_20k40k_8npu_20261203/resume_tests.log`。
停止进程证据：同目录`de_restart_stop.log`。训练提交仍由原全量校验流程触发。

启动后核验两组各8个实际worker；复用旧片共70400条已处理记录。
越过复用区间后实测30.05秒新增处理1500条，其中接受833条，约49.92输入条/秒、
27.72有效条/秒；这是短窗口吞吐，不代表完整数据的固定速度。
原始采样：同目录`de_parallel_throughput.json`。当时状态仍为preparing，尚无训练job。

本次实际续接命令（不要在现有控制器运行时重复执行）：

```bash
python scripts/run_g2p_training_pipeline.py \
  --container 6fe9680821f1 \
  --output runs/g2p_prefixpad_20k40k_8npu_20261203 \
  --cache-root runs/g2p_emilia_container_20261203 \
  --submit-training --resume-preparing --workers-per-shard 8 \
  --accept-source-changes scripts/prepare_melo_phonemes.py scripts/run_g2p_training_pipeline.py
```

## 打包并行化（2026-12-03）

28片音素生成全部结束，原始缓存统计共5,143,465条、9504.11944小时。
原串行打包对每条记录重复执行绝对路径解析，并在共享文件系统写SQLite；
2000条性能剖析中pathlib.resolve累计占6.803/7.926秒。相同2000条独立复测，
原路径验证2.303秒，缓存目录后的验证0.860秒，解析出的规范路径完全相同。
实测记录：正式输出目录`path_resolution_benchmark.json`。

按用户要求改成16个CPU进程，逐原始分片在容器本地`/tmp`完成验证、压缩JSONL、
时长/offset索引和局部查重，随后按原顺序合并成原六语种数据源，执行全局ID/规范音频路径
唯一性检查，顺序写回共享盘。路径解析缓存仅用于打包；训练默认验证路径不变，
文件级软链接仍单独解析，音频根目录越界、重复路径等检查保留。
原始音素缓存无需重新提取。

11项打包/数据约束测试通过：并行与串行的JSONL、offset、duration逐字节一致，
包括跨分片重复ID/音频/软链接别名、路径越界、前端版本混用、缓存篡改检查。
日志：`runs/g2p_prefixpad_20k40k_8npu_20261203/parallel_pack_tests.log`。

停止原打包进程后保留未完成输出：
`runs/g2p_emilia_10s_serial_partial_1796293859013717912`。
新控制器PID `3155715`，仍使用原训练输出目录；新打包位于
`runs/g2p_emilia_10s`，进度为其`packing_progress.json`和正式输出目录`pack.log`。
源码审核记录包含pack_g2p_training_cache.py、run_g2p_training_pipeline.py和
g2p_corpus.py（验证函数支持可选路径解析器并返回规范路径）。
启动时16个实际worker均已核验；训练仍须等待全量打包与校验成功后自动提交。
分片打包阶段实测30.03秒增加139776条，约4654条/秒；采样结束已写入至少1015280条。
该吞吐不包含最后全局查重、合并和散列校验；原始记录在正式输出目录
`parallel_pack_throughput.json`。不能用分片吞吐代表整条管线已完成。

## 打包完成与TensorBoard依赖修复

并行打包完成：5,143,465条、9504.119440620596小时，分语种条数为
EN 1958647、ZH 2930637、DE 65914、FR 51632、JA 126092、KO 10543。
28片合并约1489秒完成，正式`summary.json`、六语种索引和全局查重数据库均已写出。
第一次全量验证已通过数据表加载/散列检查，随后在导入SummaryWriter时报
`ModuleNotFoundError: tensorboard`，因此没有提交训练。

补齐本实验专属`logging_dependencies/`并注入本地校验和VC训练的PYTHONPATH：
TensorBoard 2.21.0、absl-py 2.1.0、grpcio 1.71.0、Markdown 3.7、
tensorboard-data-server 0.7.2、Werkzeug 3.1.3、MarkupSafe 3.0.2；
未修改容器系统Torch/Numpy/CANN。实际写入并读回loss和lr标量通过，
记录为`logging_check.json`；依赖安装日志为`logging_install.log`。

控制器已支持`--resume-packed`，只对无job ID、已完整打包且失败于全量校验的任务
重做验证，核对全部原始缓存身份和各语种文件散列，不重新生成音素或打包。
本次接续PID为`412273`，状态以pipeline_state.json为准；
旧失败日志保存在`cache_verify.before_logging_fix_*.log`。
训练仍为原8卡76800帧/卡、20k＋40k、LR7.5e-5→1.5e-5、warmup5000→0、
cond_drop_prob0.2、随机初始化；用户指定TB每100步、W&B关闭。

实际提交：`job-179629772524744245070-chenguanyu`；完整训练集 5,143,465 条，9504.119 小时。任务状态以 pipeline_state.json 和 VC 为准。

## 启动环境失败修复与重跑（2026-12-04）

旧任务`job-179629772524744245070-chenguanyu`在`szaic-mlops-npu-0005`分配8卡，
启动约80秒后Error，未完成任何optimizer update。具体错误为设置NPU设备时
`SetPrecisionMode / EC0010: No module named 'tbe'`。
原因是控制器在source CANN set_env.sh后直接覆盖PYTHONPATH以添加TensorBoard依赖，
丢掉了CANN的TBE/compiler模块路径。

修复为前置本实验依赖路径并保留已有PYTHONPATH。在同一训练镜像容器内复现了旧命令
无法找到tbe；修复后tbe和SummaryWriter同时导入成功，证据为训练输出目录
`cann_pythonpath_check.log`。正式命令额外检查8卡可见、tbe导入和一次NPU张量计算。

控制器新增`--retry-failed-start JOB_ID`：先确认旧任务已终止且没有训练更新或checkpoint，
归档旧任务日志/状态/源码指纹，然后复用全部已完成数据、重验缓存并只提交一个8卡任务。
历史记录位于`failed_attempts/<旧job ID>/`。未改模型、数据、退化策略或训练量。
本次仍从零初始化，8卡×76800帧/卡、每卡最多128条、20k＋40k累计60k；
LR7.5e-5→1.5e-5，warmup5000→0，cond_drop_prob0.2。
训练cfg_strength不适用；URGENT200验证8步、cfg_strength0.5。
W&B按用户要求关闭，TensorBoard每100步（另记录首步），JSONL每步。
输出沿用`runs/g2p_prefixpad_20k40k_8npu_20261203/`，具体新job和实测进度追加于下。

重跑核验：新job `job-179631672840047691359-chenguanyu`在`szaic-mlops-npu-0004`
单任务8卡运行；所有rank为同一个容器hostname，均完成首步特征/梯度NPU放置和有限值检查。
截至实际读回核验时已到update12，loss=42.3296557360，lr=1.8e-7（5000步warmup中），
前12步loss与梯度均有限。完整证据：训练输出目录的`restart_verified.json`、
`devices_rank0.json`至`devices_rank7.json`、`metrics.jsonl`和`restart_startup.log`。
TensorBoard目录为同输出目录的`tensorboard/`；EventAccumulator实际读取到
step1的`train/loss=39.0672111511`和`train/lr=1.5e-8`，后续每100步写入。
查看方式沿用[TensorBoard说明](../docs/TENSORBOARD.md)。这是启动验证，不是收敛结果。

实际提交：`job-179631672840047691359-chenguanyu`；完整训练集 5,143,465 条，9504.119 小时。任务状态以 pipeline_state.json 和 VC 为准。

8 rank同节点启动已核验：`job-179631672840047691359-chenguanyu-master-0`；首步loss=39.067212，TensorBoard event已写入。
