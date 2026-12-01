# Local Paths

路径迁移日期：2026-09-17。当前项目位于昇腾服务器。

| 用途 | 根目录 |
| --- | --- |
| 训练数据及已迁移评测集 | `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset` |
| 其他基准/历史资产 | `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/bench` |
| 权重 | `/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints` |
| 代码 | `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code` |

项目源码、训练输出和配置文件位于 `code/dream-gsr`。
SenSE 外部资源位于 `code/gse_baseline/SenSE`，UniPASE 位于
`code/gse_baseline/unipase`；WavLM 原始权重位于
`code/AudioFeatExtraction/wavlm/pretrained`。`code/sure-evaluation` 是指向
现有 `CGY_WORK/tools/sure-evaluation` 的软链接。

## Weights

`checkpoints` 为已有权重提供统一软链接入口，没有移动或重新下载原权重。
Dream、WavLM、Whisper、WavTokenizer、S3Tokenizer、CFM、BigVGAN、ESPnet 和音质
评测权重的具体路径见 [MODEL_DOWNLOADS.md](MODEL_DOWNLOADS.md)。

`latest.pt` 可能内嵌旧服务器的绝对路径；加载时如果该路径不存在，
会在 `latest.pt` 所在目录查找同名 checkpoint。二进制文件本身不改写。
仅加载可信的项目 checkpoint，因为训练状态包含 Python RNG/优化器对象。

## Data Availability

训练语料已迁入 `CGY_WORK/dataset`。当前确认存在 AISHELL-3、ESD、VCTK、
LJSpeech、LibriTTS-R、七种非英语 MLS 训练集、DNS-Challenge、DEMAND、FSD50K、
MusicCaps、RIRS_NOISES、WHAM!、Expresso、URGENT 训练仿真集、AATC、Common Voice
和 GigaSpeech。此前报告训练语料缺失，是因为第一轮迁移错误地把清单根目录写成了
`CGY_WORK/bench`。

`urgent2026_test/track1/nonblind_with_label` 在迁移时只有空目录；2026-10-14 已从
官方比赛页面提供的标签包补齐。`simulation_non_blind/clean/0` 含 1023 条配对 clean，
文件 ID/时长与 `nonblind_test_noisy` 全部对应；标签包中的 noisy 与现有 noisy 逐文件
SHA256 完全一致。数据来源和 clean-S3 诊断见
[实验记录](../experiment_docs/URGENT_CLEAN_S3_CFM_20261014.md)。

2026-09-17 已将 SE manifests、ASR JSONL、duration index、数据构建脚本和运行输入
中这些数据集的路径修正到 `CGY_WORK/dataset`。对每份 SE manifest 的首、中、尾
样本抽查均存在；这仍是快速路径审计，不等同于逐文件解码审计。

清单中的数据集名称、train/test 划分、样本数、时长和转写保持不变，
没有用已有测试集替换训练集，也没有静默过滤缺失音频。

训练时会先检查每份 clean/noise/RIR 文件清单的首、中、尾样本；缺失时在加载
大模型之前报出来源、清单、根目录和缺失路径。这是快速检查，不是全量音频审计，
通过它仍不能证明所有样本都可解码。

## Migration And Backup

迁移覆盖源码默认值、YAML、SE 清单、ASR JSONL、duration index 中的路径元数据、
`runs/*/config.json`、运行所需的 SCP、调度脚本和文档。
日志、历史分数和听音 demo 的输出元数据不改写，保留原实验来源。

批量修改前的原文件备份在：

```text
tmp/path-migration-backup-74gkvj7a/
```

迁移工具可重复执行；默认只预览，`--apply` 才改写且会创建新备份：

```bash
python scripts/relocate_paths.py
python scripts/relocate_paths.py --apply
python -m unittest discover -s tests -p test_relocate_paths.py -v
```

代码内的相对导入、HF 模型 ID、容器内的 `/workspace/dream-gsr`、CANN/系统库
路径不是旧服务器的数据路径，保持原样。旧 CUDA 调度参数也不属于此次路径替换。

## Training Startup

2026-11-06：本节旧启动 smoke 的临时目录、日志和 checkpoint 已按用户要求清理。
下文路径保留作历史标识；必要的 `result.json` 内容已汇入
[清理清单](../experiment_docs/SMOKE_CLEANUP_20261106.json)，说明见
[清理记录](../experiment_docs/SMOKE_CLEANUP_20261106.md)。

2026-09-17 已通过 `vc` 实测单 NPU 的完整 Dream-7B LoRA 训练链路。
使用独立生成的测试音频，不是正式训练语料，也不是小模型替代品。
保留配置中的 batch size、LoRA rank、精度、条件编码器、tokenizer 和退化策略；
训练限制为两个优化器步，关闭在线日志和验证，输出写入唯一临时目录。

| 配置 | Batch | Step 1 loss | Step 2 loss |
| --- | --- | --- | --- |
| `train_varlen_s3_sense_16k_whisper_lw_lora64_stage1.yaml` | 4 | 12.0983 | 13.1426 |
| `train_en75_mls25.yaml` | 8 | 13.4366 | 13.6775 |

两次运行的非有限 logits 均为 0；确认优化器状态已创建，checkpoint 可加载，
保存的可训练参数均有限。结果文件：

- S3/Whisper：`tmp/ascend-training-m1dzopqk/result.json`。
- WavTokenizer/WavLM：`tmp/ascend-training-_cs9_l__/result.json`。

任务 ID：

```text
S3/Whisper: job-178957897375227550286-chenguanyu
WavTokenizer/WavLM: job-178957897683071112158-chenguanyu
```

修正正式数据路径后，又使用完整生产清单运行了两条 10 秒变长训练链路。64 GiB NPU
上的原微批 4 会在长序列 batch OOM，因此改为微批 2、梯度累积 2，单 NPU 有效
batch 仍为 4。两条链路均完成两个优化器步：

| 配置 | 正式数据 loss | 结果 |
| --- | --- | --- |
| S3/Whisper | 13.3870 -> 12.8545 | `tmp/ascend-training-production-ndqoil_u/result.json` |
| WavTokenizer/Whisper | 13.7075 -> 13.4369 | `tmp/ascend-training-production-cvg8qg0w/result.json` |

两次正式数据运行的非有限 logits 均为 0，checkpoint、优化器状态及保存的可训练
参数均通过复核。任务 ID：

```text
S3/Whisper: job-178961676438104113050-chenguanyu
WavTokenizer/Whisper: job-178961679012091552854-chenguanyu
```

启动过程中修复了 NPU 初始化后的 DataLoader fork 锁等待，以及 CANN 不支持
复数 `abs` 的频谱前处理问题。DataLoader 在 NPU 上使用 `spawn`；Mel/S3/Whisper
频谱前处理、模型编码器、投影层、量化器和 Dream 均在 NPU 上运行。CPU 频谱
路径仅作为显式 parity/debug 参考。
`vc` 不再覆盖固定物理卡号，由调度器设置设备可见性。23 项相关回归测试通过。

原始全量清单启动日志在 `tmp/ascend_startup_original_s3.log`，此前在首个 batch 因
清单错误指向 `CGY_WORK/bench` 而失败。新增提前检查后的日志在
`tmp/ascend_startup_preflight.log`，同样暴露了该路径问题；音频实际位于
`CGY_WORK/dataset`。当前正式数据短跑证明单 NPU 训练可以启动并更新参数，但不代表
长期稳定性或辅助 ASR 分支已验证。4 NPU DDP 已使用正式数据完成两步更新，并另行
通过带统一日志、逐 rank 日志和控制器日志的回归检查。

诊断脚本：`scripts/ascend_training_smoke.py`；复现调度命令见
[docker/README.ascend.md](../docker/README.ascend.md#full-model-startup-diagnostics)。
