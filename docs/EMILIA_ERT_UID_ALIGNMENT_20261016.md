# Emilia ERT metrics 与本地 Emilia UID 对齐

审计日期：2026-10-16。

## 文件

- 完整 ERT 元数据：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/Emilia_ERT/metrics.scp`
- 大小：`6,134,693,898` bytes
- SHA256：`682b1e7ed1bdf7ab39df1c072a59eb8caa059ea887e29abcd19a521b872bd7e4`
- 原先的零填充版本保留为
  `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/Emilia_ERT/metrics.scp.incomplete_20261016`，
  未用于本次统计。

本地对照清单为：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/
sense_emilia_selected_20261005/prepared/metadata/{DE,EN,FR,JA,KO,ZH}.jsonl
```

匹配键为 `metrics.scp.uid` 对 `jsonl.id`，没有使用行号、TAR 偏移或文件名猜测。

## 总体结果

| 清单 | 条数 | 时长 |
|---|---:|---:|
| ERT | 9,310,186 | 26,133.854 h |
| 本地 Emilia selected | 8,553,231 | 23,674.409 h |
| UID 交集 | 3,951,177 | 11,707.600 h |

UID 交集占 ERT 的 42.44%，占本地 selected 的 46.20%。

交集时长按 ERT 的 `length(s)` 求和；由于交集样本的本地时长全部只差不超过 0.05 秒，
该数值也可视为本地对应音频的共享时长。

## 独立可用清单

已生成：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/Emilia_ERT/
uid_intersection_20261016/
├── metadata/{de,en,fr,ja,ko,zh}.jsonl
└── summary.json
```

每条 JSONL 记录包含本地 `audio_path`、`text`、`duration`、`language` 等训练字段，
以及完整的 `ert` 指标字典。训练或筛选时直接读取 `audio_path`；`ert.tar_locator` 只是
ERT TAR 中的来源定位信息，不需要下载 ERT 音频 TAR。各语言文件的条数和时长见
`summary.json`。

交集时长核对结果：3,951,156 条的绝对差不超过 0.01 秒，其余 21 条不超过 0.05 秒，没有超过 0.05 秒的样本。这说明交集 UID 基本对应同一批音频。

## 语言交集

| 语言 | ERT 条数 | 本地条数 | 交集 | 交集/ERT | 交集/本地 |
|---|---:|---:|---:|---:|---:|
| DE | 166,600 | 108,959 | 53,801 | 32.29% | 49.38% |
| EN | 4,619,380 | 3,603,911 | 1,772,461 | 38.37% | 49.18% |
| FR | 78,751 | 83,066 | 22,594 | 28.69% | 27.20% |
| JA | 203,264 | 151,573 | 65,957 | 32.45% | 43.52% |
| KO | 11,640 | 15,918 | 4,860 | 41.75% | 30.53% |
| ZH | 4,230,551 | 4,589,804 | 2,031,504 | 48.02% | 44.26% |

## ERT 自身的采样率和 DNSMOS 分布

| 采样率 | 条数 |
|---:|---:|
| 24,000 Hz | 4,585,352 |
| 32,000 Hz | 4,059,798 |
| 44,100 Hz | 665,036 |

ERT 的 `dnsmos` 字段中，`dnsmos > 3.40` 有 3,812,374 条（40.95%）。因此它不是已经按我们当前 DNSMOS 阈值筛好的清单。

在 UID 交集上，ERT `dnsmos` 与本地清单 DNSMOS 的平均差为 `-0.0081`（ERT 减本地），可以作为近似一致的质量参考；正式筛选仍应以本地音频实际重新计算的指标为准。

ERT 的 `transcript` 和本地 `text` 并非同一文本来源。仅做大小写折叠和空白归一化后，交集文本完全一致的有 619,738 条，其余大多是 ASR 转写与原始文本差异，不能用文本不一致否定 UID 对齐。

## UTMOS/NISQA 筛选规则

ERT 的 README 只说明发布版采用了 **SQA+SED** 筛选策略，没有公布 UTMOS 或 NISQA 的
阈值、分位数或 AND/OR 组合规则。`utmos` 和 `nisqa` 在 `metrics.scp` 中是保留下来的
质量评估结果，不能据此推断它们参与了筛选。

原始 Emilia 论文（[arXiv:2501.15907](https://arxiv.org/abs/2501.15907)）公开的
Emilia-Pipe 规则是：目标语言且 Whisper 语言置信度不低于 80%、DNSMOS P.835 OVRL
不低于 3.0，以及基于平均字符时长的 1.5×IQR 异常值剔除；论文没有 UTMOS/NISQA
筛选条件。ERT README 没有说明它是否完全复用了这套阈值，因而不能把论文规则直接
当作 ERT 的 UTMOS/NISQA 规则。

## 使用结论

可以通过 `uid` 将 ERT 的 `dnsmos`、`utmos`、`nisqa`、SIGMOS 等指标挂到本地 Emilia 音频上。使用时应：

1. 只对 UID 精确交集做映射；
2. 对当前 24 kHz 数据优先选择 ERT `fs=24000`，或明确执行重采样；
3. 不按 `path` 的 TAR 偏移寻找本地文件；`path` 只用于恢复 ERT 发布版 TAR 中的 MP3；
4. 不把 ERT 的 `dnsmos` 直接当作本地 DNSMOS 重新筛选结果，除非确认两边模型和版本完全一致。
