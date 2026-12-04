# 每 10k updates 的真实生成验证

用户在 2026-12-01 指定从 URGENT2026 抽 200 条，所有现有训练 pipe 每 10000 个 optimizer updates 做一次生成验证，并补测近期模型保留的历史 checkpoint。

## 固定数据与指标

- 公共配置：[urgent200.json](../configs/evaluation/urgent200.json)；冻结清单：[urgent200_manifest.json](../configs/evaluation/urgent200_manifest.json)。
- 从官方 nonblind 1023 对中按语言和时长（≤10秒 / >10秒）比例分层、最大余数分配名额，再以 seed=20261201 抽取。200 条共 1546.24735 秒；118 条≤10秒，82 条>10秒；英语98、中文44、德语20、法语19、西语19。
- 每个 checkpoint 使用完全相同的 ID、noisy/clean 配对、原文、语言与 seed。输入只创建软链接，不覆盖数据、不对参考文本截断。长音频以10秒窗口、1秒重叠生成，拼回完整音频后评分。
- DNSMOS：SIG、BAK、OVRL、P.808；NISQA：MOS，另保存 NOISINESS、DISCONTINUITY、COLORATION、LOUDNESS。
- 语义指标：OWSM v3.1 EBF，beam5、逐条、官方语言及 whisper_basic 规范的 CAcc、WER、CER。这里不是 training masked-token accuracy，也不把 ASR 分数伪称 token accuracy。
- 这200条现用于训练监控；今后完整URGENT1023的结果包含已反复观察的子集，须标记，不能再称完全独立的留出测试。清单保存另外823条ID，未自动改变原有全量评测口径。

## 训练接入

下列项目自有正式训练入口默认接入，不需要每份 YAML 重复添加配置：

| 入口 | 覆盖 |
|---|---|
| `enhance_cfm/train.py` | S3、LongCat clean/noisy 等独立 CFM |
| `enhance_joint_cfm/train.py` | Native latent 联合、冻结 OmniASR-CTC 等连续条件 CFM |
| `train.py` | Dream/Native 独立语义 DLM，包括 S3/LongCat backend |
| `enhance_ar/train.py` | Native AR，复用公共 checkpoint 保存回调 |
| `scripts/train_sense_cfm_ascend.py` | 保留的 cold/hot CFM、Bridge、legacy-input 版本 |

触发按实际累计 optimizer update：10000、20000、30000…，不是 microbatch、epoch 或每阶段重新计数。即使原有保存间隔不整除10000，也额外保存编号 checkpoint。只有 rank0 在权重写完后发布原子请求；末次重复保存不重复排队。CFM/连续入口的 smoke、stress、benchmark 不发布正式验证任务。历史第三方基线仓库的训练脚本、演示脚本不属于项目正式训练 pipe。

公共模块 `urgent_validation.queue` 只依赖Python标准库，训练端不导入质量模型，不启动VC，不占训练卡。配置在训练进程首次使用时缓存，避免每步读取NFS；改配置后需新进程生效。环境变量 `URGENT_VALIDATION_CONFIG` 可指定一份完整替代配置，生产默认启用。历史训练的loss、数据/优化器配置和推理算法未因此更改。

请求保存在 `<训练目录>/validation_urgent200/update_XXXXXXXX/request.json`，队列索引在 `runs/urgent200_validation/queue/`。编号checkpoint必须保留至评分结束；不要删除、覆盖或拿model_last.pt替代。legacy trainer不轮换删除编号checkpoint，避免排队任务丢失权重；Dream/AR结束时也不重复覆盖同一步刚刚排队的checkpoint。

## 各模型推理语义

统一 batch=1、CFM8、CFG0.5、seed0，DLM存在时2步；AR仍按原来的自回归生成。没有训练CFG空分支的历史配置使用CFG0，并明确记录。

- 独立 S3/LongCat clean CFM 使用逐chunk clean GT token，标签为oracle；LongCat noisy使用noisy token。不会悄悄换成Dream预测token。
- 独立语义模型使用当前checkpoint产生token，并配公共配置中固定的S3/LongCat CFM60k解码器；S3解码器的架构配置及声码器路径一并固定，避免残留历史28层解码配置。后续换解码器必须建立新协议，不能混入同一条曲线。
- 连续条件模型复用 `enhance_joint_cfm.inference`，保持checkpoint结构、现有生成latent和采样算法。此前审计发现的Native长度/masking差异未在这次验证接入中修改；见[审计](../experiment_docs/CFM_LOSS_GENERATION_AUDIT_20261201.md)。
- S3/LongCat CFM沿用EMA、sway=-1、RMS匹配；连续模型沿用model权重、均匀Euler、直接声码器输出。S3 oracle保留noisy原幅度；LongCat沿用官方幅度编码和现有外部音频peak处理。协议写入`inference_protocol.json`，这些跨实现差异仍需单独归因。
- LongCat必须使用`official_pcm16_float`和32767倍率，仅作用于semantic前端。声码器复用已修复NPU replicate-padding的BigVGAN，不改模型算子。

## 本地消费者

每个消费者独占一张指定空闲本地NPU，依次执行推理、DNSMOS/NISQA、ASR、写指标；不同checkpoint可跨空闲卡并行。它不调用VC。示例（仓库根目录）：

```bash
python -m urgent_validation.worker --device 4
python -m urgent_validation.worker --device 5
python -m urgent_validation.worker --device 6
```

消费者需在宿主机Docker可用环境持续运行；仅发布请求不等于评分完成。`state.json` 明确区分 queued（尚无state）、running、failed、complete，包含当前阶段、PID、设备与错误。每卡及每个任务都加文件锁，防止重复评分。worker异常中断留下running状态时应先检查容器；不会自动启动第二份同任务。失败记录不当作完成，也不盲目循环重试。

修复失败原因后，可用`--request /绝对路径/request.json --retry-failed`补跑一个明确任务；已经完整通过ID校验的音频和质量评分会复用。此处Docker是HPC包装命令，可能掩盖容器非零退出码，因此各阶段还必须有容器内成功标记。TensorBoard 2.21依赖保存在`runs/urgent200_validation/logging_dependencies/`，publish容器通过PYTHONPATH加载；该依赖目录是运行资产，不能作为smoke清理。

推理使用`ascend-cfm-cann8.2-torch2.6`；质量使用`eval-ascend-cann8.2-v2`；ASR使用`ascend-espnet-cann8.2`。home保持同一绝对挂载路径。checkpoint先复制到节点本地，再剔除optimizer等训练专用状态，保留模型/EMA权重。模型在NPU，DNSMOS沿用CPU ONNX。

补测/状态命令：

```bash
python scripts/backfill_urgent200.py             # 预览
python scripts/backfill_urgent200.py --enqueue   # 当前五组所有保留的10k倍数checkpoint
python scripts/urgent200_status.py
```

## TensorBoard、W&B与完整性

- 原训练`tensorboard/`中新增`valid_urgent200/{DNSMOS_SIG,DNSMOS_BAK,DNSMOS_OVRL,DNSMOS_P808,NISQA_MOS,CAcc,WER,CER,...}`。
- 统一曲线目录为`runs/urgent200_validation/tensorboard/`，Native/CTC两阶段按相同实验名合并，横轴用checkpoint的累计update。
- 同时记录该checkpoint之前最多500步的`train_window500/fm_loss`、`fm_conditioned`、适用的`semantic_ce`，以及日志存在时的`exposure/audio_hours`。这是窗口均值，不能混称逐步loss。
- 异步评测不向训练W&B run回写已过去的step；每次保存可导入W&B的`wandb_evaluation_metrics.json`，保留训练实验、checkpoint、协议和步数关联。
- `metrics_summary.json`只有在音频、DNSMOS、NISQA、ASR都包含期望的200个唯一ID且数值有限时才发布。每条原始CSV、transcripts、命令和阶段日志全部保留。纯链路诊断使用独立目录及diagnostic标签，不能出现在正式200条曲线上。
- TensorBoard应设置正数刷新间隔（如30秒），仍用[原有SSH/VS Code转发方式](TENSORBOARD.md)。

## 早期收敛观察

对2026-12-02完成的5组模型历史补测，20k固定URGENT200生成验证已经能较好反映最终收敛性能的明显差距：明显领先或落后的模型在20k通常已呈现相同方向，后续完整URGENT排序没有改变。因此新实验默认把20k作为第一次真实生成筛选点，观察CAcc和DNSMOS OVRL；若不同方案在20k差距较小，则继续保留并观察30k/40k，不能用20k单点决定近邻模型的最终名次。该结论是当前模型和统一验证协议下的经验规则，不替代最终1023条评测。

实验启动与补测状态见[本次记录](../experiment_docs/URGENT200_VALIDATION_20261201.md)。

2026-12-01按用户要求取消LongCat rate-matched的6个请求，当前补测范围为5组、36个checkpoint。取消索引保留`cancelled=true`，以便已启动消费者仍能处理其缓存的队列文件名；旧消费者读取的终止标记使用`failed`并带`cancelled=true`，新worker直接跳过取消请求，状态脚本将它们单列为`cancelled`，不计入活动或失败任务。对应实验权重、音频和TensorBoard曲线已删除。
