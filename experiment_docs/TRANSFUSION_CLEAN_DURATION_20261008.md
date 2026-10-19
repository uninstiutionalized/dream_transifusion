# 2026-10-08：Emilia / MLS clean 时长筛选

后续仅改变采样比例：当前英语/中文/其他语言 = 7:2:1，组内文件等概率，详见
[当前采样记录](TRANSFUSION_LANGUAGE_SAMPLING_20261008.md)。本页库存/筛选结果仍有效，
下表抽样概率及下文入口记录的是时长筛选完成时的上一版时长加权配方。

当前 clean 仅采用 Emilia 和 MLS，在既有 DNSMOS OVRL >3.40 清单上，
按原始音频的现有时长索引保留 **0.5 ≤ duration ≤ 30 秒**。
严格剔除 `<0.5` 或 `>30`，保留两个端点；不额外复查贴近 30 秒的录音，不加边界容差。
此处筛的是裁剪前的原始时长，训练时超过 10 秒的文件仍随机裁取 10 秒。
只调整训练清单，源音频、历史清单和 checkpoint 均未删除。

## 采用量

| clean 数据集 | 筛前条数 | 剔除条数 | 筛后条数 | 筛后小时 | 数据集抽样概率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Emilia | 8,553,231 | 2 | 8,553,229 | 23,674.391854 | 93.616553% |
| MLS | 389,612 | 0 | 389,612 | 1,614.289555 | 6.383447% |
| 合计 | 8,942,843 | 2 | 8,942,841 | 25,288.681410 | 100% |

没有短于 0.5 秒的样本；剔除的两条均来自 `emilia_zh_sr32000`，各 30.0255 秒，
共 60.051 秒。恰好 30 秒的 802 条均保留，清单没有恰好 0.5 秒的样本。
相对于 Emilia 包根目录的剔除路径为：

```text
ZH/ZH_B00054/ZH_B00054_S05083/mp3/ZH_B00054_S05083_W000003.mp3
ZH/ZH_B00062/ZH_B00062_S01959/mp3/ZH_B00062_S01959_W000007.mp3
```

| 语种 | 筛后条数 | 筛后小时 |
| --- | ---: | ---: |
| 中文 zh | 4,589,802 | 12,428.674610 |
| 英语 en | 3,603,911 | 10,390.585479 |
| 德语 de | 259,514 | 920.424145 |
| 法语 fr | 166,636 | 569.873099 |
| 西班牙语 es | 89,766 | 370.467183 |
| 日语 ja | 151,573 | 296.243224 |
| 荷兰语 nl | 29,585 | 121.591011 |
| 意大利语 it | 20,618 | 85.498337 |
| 波兰语 pl | 10,121 | 41.661350 |
| 韩语 ko | 15,918 | 40.722898 |
| 葡萄牙语 pt | 5,397 | 22.940073 |

仍按 21 个语言/采样率来源的筛后小时数选择来源，来源内部等概率、有放回抽文件，
没有另设语种组或 Emilia/MLS 均衡份额。采样机制详见[上一版数据记录](TRANSFUSION_EMILIA_MLS_20261008.md)。
DNS noise、DEMAND、ESC-50 共 56,085 条 / 161.121618 小时，
DNS RIR 共 60,248 条 / 16.788471 小时，其清单与权重均保持原样，不参与本次时长筛选。

## 配置、产物与验证

当前入口：[emilia_mls_ovrl340_duration.yaml](../configs/data/archive/emilia_mls_ovrl340_duration.yaml)。
Stage 1/2 和输入/不输入 noisy Mel 的四个生产配置及两个默认别名均引用该入口。
输出目录为 `runs/transfusion_qwen3_06b_prefix[_no_noisy]_emilia_mls340_dur05_30_stage{1,2}`。
50k + 100k 更新、学习率、warmup、条件概率、模型结构和两阶段退化策略均未改变。

筛选脚本：[filter_clean_duration.py](../scripts/filter_clean_duration.py)。默认输入为
`configs/data/emilia_mls_ovrl340.yaml` 和 `runs/transfusion_emilia_mls_20261008/summary.json`；
这两个历史文件保留不变。再次运行需通过 `--output` 和 `--config-output` 指定新位置，防止覆盖历史产物。
Emilia 使用 `sense_emilia_selected_20261005/prepared/duration_index/emilia_<lang>.durations.json`；
MLS 使用 `runs/mixedrate_training_data_20261008/mls_<language>.retained.tsv` 的 `duration_seconds`。

产物位于 `runs/transfusion_emilia_mls_duration_20261008/`：

- `summary.json`：各来源/语种/数据集的条数、小时数、抽样比例和筛前后审计信息。
- `*.excluded.tsv`：每个来源的剔除路径、时长和原因。
- `emilia_zh_sr32000.json` 与 `packed/`：唯一成员发生变化的来源清单及打包索引；其余来源复用原清单。

已核对全部来源的索引覆盖、边界统计和小时数守恒；新中文清单逐项等于旧清单去掉两条，
并逐项检查其 3,527,748 个打包路径及 manifest SHA256。已确认被剔除的两个源文件仍存在，
noise/RIR 配置完全一致。四个生产配置、两个别名和完整 clean 历史配置的阶段衔接检查通过，
带/不带 noisy Mel 的两阶段控制器 dry-run 均通过，脚本语法检查通过。
本次仅进行清单和配置检查，未提交训练/推理/评测任务；job ID、镜像、节点、NPU、checkpoint 和采样步数不适用。
此前 NPU smoke 见[两阶段接入记录](TRANSFUSION_TWO_STAGE_20261008.md)，不视为本次新清单的训练结果。
