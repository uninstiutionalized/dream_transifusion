# 训练 loss 与 URGENT200 验证曲线：精简快照

导出时间：2026-12-04 03:37 UTC。文件随 Git 仓库分发，无需服务器上的原始 runs、音频或权重。
7组模型，38个完整的200条验证结果；event与指标JSON合计约1.17 MB。
所有39690个标量均已用TensorBoard EventAccumulator逐项读回，对照来源核验step和数值。

从仓库根目录启动：

```bash
python -m pip install tensorboard==2.21.0
python -m tensorboard.main \
  --logdir experiment_docs/tensorboard_snapshot_20261204/tensorboard \
  --host 127.0.0.1 --port 6006 --load_fast=false \
  --samples_per_plugin scalars=2000 --reload_interval 0
```

浏览器打开 http://127.0.0.1:6006/#scalars；在服务器启动时沿用SSH/VS Code端口转发。
横轴选择Step。快照固定，不随正在运行的训练自动更新。

| 模型目录 | 训练截止update | 训练采样点 | 已完成验证update |
|---|---:|---:|---|
| S3_clean_8NPU | 60000 | 602 | 10k、20k、30k、40k、50k、60k |
| LongCat_clean_8NPU | 60000 | 602 | 10k、20k、30k、40k、50k、60k |
| LongCat_noisy_4NPU | 120000 | 1202 | 10k至120k，每10k一次 |
| Native_DLM_CFM | 60000 | 602 | 10k、20k、30k、40k、50k、60k |
| CTC_noisy_CFM_canonical | 60000 | 602 | 10k、20k、30k、40k、50k、60k |
| CTC_clean_CFM | 21192 | 214 | 10k、20k |
| G2P_prefixpad_CFM | 5202 | 54 | 尚无完成的验证；没有填零或外推 |

训练曲线按每100个optimizer updates保留当步原始值，并保留首末步和阶段边界；
不是窗口平均。`train/fm_loss`为CFM损失，`train/fm_conditioned`/`train/fm_dropped`
区分条件分支；Native另含`train/semantic_ce`与训练masked-token准确率`train/token_accuracy`。
学习率、累计有效音频小时数等也保留。第二阶段使用累计step，未从零计数。

验证精度为`valid_urgent200/CAcc`，同时保留WER、CER、完整DNSMOS和NISQA。
CAcc是增强后ASR字符准确率，与训练token accuracy不同。
每个已完成的验证点全部保留；`train_window500/*`是对应checkpoint之前500步的训练均值，
与`train/*`的采样原始值明确区分。

数据固定为[URGENT200清单](../../configs/evaluation/urgent200_manifest.json)，
SHA256和来源清单见[manifest.json](manifest.json)。各模型目录的`validation.json`
保存checkpoint、指标和推理协议。验证采用CFM8步、CFG0.5，Native语义生成2步；
S3/LongCat clean组使用clean GT条件。权重选择、采样器、RMS处理仍按各自已登记协议，
并非所有模型的系统实现完全相同，详见[验证说明](../../docs/URGENT200_VALIDATION.md)。

历史Native为8卡×38400帧，只有canonical名义帧预算的一半；LongCat noisy为4卡
40k＋80k，横轴没有缩成8卡步数。其他已列canonical实验为8卡×76800帧。
比较训练量时同时看`train/audio_hours`。G2P仅使用完整≤10s训练句，数据池与随机裁剪基线不同。
已退役的LongCat rate-matched和Dream Transfusion不加入本次活动模型快照。

重新导出到新的目录（需能访问服务器原始日志；不修改原训练数据）：

```bash
python scripts/export_compact_tensorboard.py --output experiment_docs/tensorboard_snapshot_NEW
```

本次代码发布检查：Python/JSON/Shell语法通过；G2P真实CFM端到端5项测试独立运行通过，
其余37项前端、分片、打包、CTC条件和验证测试通过。将全部模块合并到一个pytest进程时，
旧测试的SenSE导入缓存会导致G2P的3项导入失败；独立运行真实训练模块已排除该测试隔离问题。
正式8卡训练也已完成前向、反向、设备放置和TensorBoard写入验证。
