# Emilia ERT 三指标质量子集

构建日期：2026-10-29。用户指定三个条件同时满足：**DNSMOS > 3.4、UTMOS > 3、NISQA > 3**。
所有比较均使用 ERT 保存的完整数值，严格大于、不先四舍五入；排除缺失、非数值和非有限值。
DNSMOS 使用 `dnsmos`（OVRL），不是 `dnsmos_pro` 或本地 Emilia 包的历史筛选标签。
这套规则由本项目指定，不代表 ERT 发布方未公开的筛选策略。

## 结果

| 语言 | 全量 ERT 合格条数 | 全量时长 / h | 本地音频子集条数 | 本地时长 / h |
| --- | ---: | ---: | ---: | ---: |
| 德语 | 40,366 | 100.232263 | 36,274 | 90.971701 |
| 英语 | 1,606,465 | 4,929.117795 | 1,452,478 | 4,483.542445 |
| 法语 | 12,711 | 26.693371 | 11,573 | 24.355307 |
| 日语 | 51,217 | 91.165429 | 47,351 | 84.394285 |
| 韩语 | 2,944 | 6.967424 | 2,769 | 6.582882 |
| 中文 | 1,300,285 | 3,331.535561 | 1,189,586 | 3,064.129112 |
| **合计** | **3,013,988** | **8,485.711843** | **2,740,031** | **7,753.975732** |

全量从 9,310,186 条 ERT 元数据筛选；本地子集从已有 3,951,177 条 UID 对齐记录筛选。
全量合格记录中还有 273,957 条未匹配到这批本地音频，不能将全量合格记录数当作本地音频数量。
本地源本身是此前下载的 `sense_emilia_selected_20261005` 子集，UID 对齐方法见
[既有审计](EMILIA_ERT_UID_ALIGNMENT_20261016.md)。

时长按完整片段累计：全量 ERT 使用 `length(s)`，本地使用对齐清单的 `duration`，单位秒，求和后除以 3600。
本次未新增时长、语言或采样率筛选，也未裁剪或重编码音频；表中不是按每条 10 秒估算的训练时长。
后续训练的最长 10 秒随机裁剪及分桶在训练管线中执行。

本地子集的逐条均值为 DNSMOS **3.470939**、UTMOS **3.796151**、NISQA **4.610275**。

## 来源与输出

数据根为 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset`。

- 评分来源：`Emilia_ERT/metrics.scp`，SHA256 `682b1e7ed1bdf7ab39df1c072a59eb8caa059ea887e29abcd19a521b872bd7e4`。
- 本地对齐清单：`Emilia_ERT/uid_intersection_20261016/metadata/{de,en,fr,ja,ko,zh}.jsonl`。
- 音频根：`sense_emilia_selected_20261005/audio`。
- 输出根：`Emilia_ERT/quality_dnsmos_gt3p4_utmos_gt3_nisqa_gt3_20261029`。

输出内容：

```text
quality_dnsmos_gt3p4_utmos_gt3_nisqa_gt3_20261029/
├── README.md
├── summary.json
├── metrics.scp
├── metadata/{de,en,fr,ja,ko,zh}.jsonl
├── filelists/<language>_sr<sample_rate>.json
├── validation_full_ert.json
└── validation_local.json
```

`metrics.scp` 包含全量合格的 34 列评分数据，其 `path` 仍是 ERT TAR 定位符。
本地训练/读取应使用 `metadata/*.jsonl` 的 `audio_path` 或 13 个 `filelists/*.json`，
后者兼容项目的 `load_filelist_manifest` 接口。音频直接引用原目录，无需复制。
JSONL 保留原行内容，包括原文本、原 `data_source` 来源标签和完整 `ert` 字典；
本次筛选身份及条件记录在新目录的 `summary.json` 和文件清单中。

`summary.json` 记录各来源的 SHA256、各语言及采样率统计和分数均值/最低值。
复核文件记录输出全量评分检查、JSONL 条数/时长检查、文件清单一致性。
构建时抽查 419 个音频路径均存在；不是全量音频解码验证。

## 复现命令

使用 [filter_emilia_ert_quality.py](../scripts/filter_emilia_ert_quality.py)，输出目录必须不存在：

```bash
python scripts/filter_emilia_ert_quality.py \
  --ert-scp /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/Emilia_ERT/metrics.scp \
  --local-metadata-dir /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/Emilia_ERT/uid_intersection_20261016/metadata \
  --audio-root /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005/audio \
  --dnsmos 3.4 --utmos 3.0 --nisqa 3.0 \
  --output-dir /path/to/new/output
```

本次为本地 CPU 元数据处理，未提交训练、推理或模型评测任务；无 checkpoint、学习率、采样步数或 VC job ID。
原有训练配置保持其历史数据入口，本子集作为独立数据资产保存。
