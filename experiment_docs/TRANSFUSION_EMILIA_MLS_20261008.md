# 2026-10-08：clean 限定为 Emilia 和 MLS（时长筛选前记录）

后续已按原始时长索引保留 0.5–30 秒（含端点），剔除 Emilia 的两条超长录音。
当前采用量与训练入口见[时长筛选记录](TRANSFUSION_CLEAN_DURATION_20261008.md)；本页保留筛选前统计。

按用户要求，将当前两阶段 Transfusion 的 clean 来源限定为 Emilia 和 MLS。
数据入口为 [emilia_mls_ovrl340.yaml](../configs/data/archive/emilia_mls_ovrl340.yaml)，完整采用信息和语种统计为
`runs/transfusion_emilia_mls_20261008/summary.json`。

| clean 数据集 | 文件数 | 小时 | 抽到该数据集的概率 |
| --- | ---: | ---: | ---: |
| Emilia | 8,553,231 | 23,674.408535 | 93.616557% |
| MLS | 389,612 | 1,614.289555 | 6.383443% |
| 合计 | 8,942,843 | 25,288.698090 | 100% |

Emilia 包含中、英、德、法、日、韩 6 种语言，按语言/原始采样率划分为 14 个来源。
MLS 为德、荷、法、西、意、葡、波兰语 7 个训练来源。
逐项复用此前采用的文件清单和时长权重；Emilia 保持已筛包不变，MLS 严格 calibrated OVRL >3.40。
未重新评分或删除源音频。其余 clean，包括此前待定情感/表达性来源，当前均不参与抽样。
DNS noise、DEMAND、ESC-50 与 DNS RIR 的清单/权重不变，两阶段退化策略不变。

## 采样含义

每次从 21 个来源中按 `P(source)=hours(source)/sum(hours)` 选择一个，
再在该来源中用 `random.randrange(len(source))` 等概率抽一条文件，有放回。
因此 `P(file)=P(source)/num_files(source)`；同一个来源内，2 秒文件与20 秒文件的入选概率相同。
选到文件后才统一重采样至 24 kHz，超 10 秒随机裁 10 秒，短文件保留原长度。
来源权重按小时分配，但文件内部不按时长加权，不是对全部音频秒数做均匀抽样。

当前没有将 Emilia 与 MLS 设置成 1:1，也没有恢复旧语种组平衡。
旧 Whisper 主线实际使用 `configs/data/en_zh_mls_612_v2.yaml`：
英语组/中文组/MLS 组份额为 6:1:2，组内来源按时长加权，来源内部均匀抽文件。
其中旧 ESD 的 mixed 内容当时归入英语组，是历史组标签，不是纯英文库存比例。
更早的 `en75_mls25.yaml` 为英语组 75% / MLS 组 25%。
这些都属于人为设定分组份额，不意味着每个数据集一律等概率。

## 配置与复现

Stage 1 和 Stage 2、输入/不输入 noisy Mel 四个生产配置均引用新数据入口。
输出目录改为 `runs/transfusion_qwen3_06b_prefix[_no_noisy]_emilia_mls340_stage{1,2}`，
避免与上一版完整 clean 配方混用。仍用 `scripts/train_transfusion_two_stage.py` 启动；
50k + 100k 更新、两支路 LR/warmup、条件概率不变。

前一版两阶段配置归档为 `configs/transfusion/qwen3_06b_prefix*_stage{1,2}_all_clean.yaml`，
已有全 clean 单/四卡 smoke 使用各运行目录的 `config.json` 复现。
历史验证结果见[两阶段接入记录](TRANSFUSION_TWO_STAGE_20261008.md)，不将它们当作新清单训练结果。
本轮仅变更配置和文件清单引用，检查清单集合、权重、继承解析与阶段匹配。
抽查 63 条路径：21 条 FLAC/WAV 检查 header，42 条 MP3 检查存在且非空；未提交新训练任务。
