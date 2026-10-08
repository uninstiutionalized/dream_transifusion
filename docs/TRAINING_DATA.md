# 当前训练数据：Emilia + MLS（2026-10-08）

**新版 Transfusion 入口**使用 `configs/data/emilia_mls_transfusion_lang721.yaml`，
在同一质量筛选清单上增加原始时长 `[0.5, 30]` 秒筛选（少两条），并按英语/中文/其他语言
`7:2:1` 抽样、动态帧组批，详见 [A800 移植说明](TRANSFUSION_A800.md)。
下面的按小时数加权及旧长度分桶说明适用于原 Whisper/MoT 入口。

当前 Whisper 系列（含 Native162M DLM）和 MoT Gaussian / Bridge 的两阶段配置继承
`configs/train_varlen_s3_sense_16k_whisper_lw_lora64_stage1.yaml`，使用
`configs/data/emilia_mls_dnsmos_gt34.yaml`。

Clean speech **只包含 Emilia 和 MLS，严格要求 DNSMOS OVRL > 3.4**。
Emilia 直接读取 hankun 的共享原始数据，MLS 仍引用 gyw 的官方 train split；不复制音频。
噪声、RIR 列表及权重沿用 `en_zh_mls_612_v2.yaml`，两阶段退化设置不变。
旧配方和已有 run 配置保留作实验记录。

## 数据来源和筛选

- Emilia：`/aistor/hpc_stor03/sjtu_home/hankun.wang/Datasets/Emilia_Dataset/raw`。
  等价的用户提供路径为 `/hpc_stor03/sjtu_home/hankun.wang/Datasets/Emilia_Dataset/raw`。
  从 `EN/`、`ZH/`、`DE/` 直属的 `*.jsonl` 批次元数据读取 `wav`、`duration`、`dnsmos`，
  音频根目录为对应语言目录。只枚举批次 JSONL，不递归扫描音频树。
- 当前 **EN/ZH/DE 可读取**。FR、KO 目录权限为 `dr-x------`（owner: hankun.wang），
  当前账号不可读；JA 目录不存在，因此这三种 Emilia 语言不进入当前清单。
  MLS 法语仍然保留。补齐权限或路径后，可以用 `--emilia-languages` 指定新增语言并重建。
- [Emilia 官方处理代码](https://github.com/open-mmlab/Amphion/blob/main/preprocessors/Emilia/main.py)
  将 `ComputeScore(..., False)["OVRL"]` 写入 `dnsmos`，对应非 personalized 的校准后 OVRL。
- MLS：从 `configs/manifests/mls_*.json` 的原始官方 **train** 清单重新筛选，
  复用 `outputs/dnsmos_clean_speech/by_source/mls_*/dnsmos.csv` 的校准后 `OVRL`。
  不纳入 dev/test，不沿用旧清单额外的 SIG/BAK 门槛，也不使用 P808_MOS 或 OVRL_raw。
- 严格比较原始分数，不预先四舍五入；**等于 3.4 的条目不保留**。
  缺失、NaN、无穷评分及非正时长被排除；重复路径和缺失评分行会报错。
  不新增 transcript 筛选，增强训练不要求音频与 transcript 逐字对齐。

## 保留量与采样

来源采样概率 = 该来源保留小时数 / 全部保留小时数；选中来源后均匀抽取句子。
长度分桶保持该来源边际分布，不再采用旧的 EN:ZH:MLS = 6:1:2 人工配比。
下表是整句元数据时长之和，不是训练时随机裁剪后实际见过的时长。

| 数据源 | 语言 | 条数 | 小时 | 来源采样概率 |
| --- | --- | ---: | ---: | ---: |
| emilia_en | 英语 | 3,603,911 | 10,390.594 | 42.0195% |
| emilia_zh | 中文 | 4,589,804 | 12,428.692 | 50.2616% |
| emilia_de | 德语 | 108,959 | 294.435 | 1.1907% |
| mls_german | 德语 | 150,555 | 625.990 | 2.5315% |
| mls_dutch | 荷兰语 | 29,585 | 121.591 | 0.4917% |
| mls_french | 法语 | 83,570 | 346.142 | 1.3998% |
| mls_spanish | 西班牙语 | 89,766 | 370.467 | 1.4982% |
| mls_italian | 意大利语 | 20,618 | 85.498 | 0.3458% |
| mls_portuguese | 葡萄牙语 | 5,397 | 22.940 | 0.0928% |
| mls_polish | 波兰语 | 10,121 | 41.661 | 0.1685% |
| **合计** | **9 种语言** | **8,692,286** | **24,728.011** | **100%** |

Emilia 来源占比 **93.4718%**，MLS 占比 **6.5282%**。

`samples_per_epoch: 1000000` 保持不变，是有放回抽样的虚拟 epoch，
不代表每个 epoch 遍历全部清单。当前仍按最长 10 秒裁剪，分桶边界为 `[3, 4.5, 6, 7.5, 9, 10]`。

## 清单和复现

- 数据配置：`configs/data/emilia_mls_dnsmos_gt34.yaml`。
- 文件清单及统计：`configs/manifests/emilia_mls_dnsmos_gt34/{source}.json`、`summary.json`。
- 时长索引：`configs/duration_index/emilia_mls_dnsmos_gt34/{source}.durations.json`。
- 清单/索引按仓库惯例被 Git 忽略；生成脚本和数据配置可追踪。
- 当前清单不引用先前 transport 包的 `unpacked/`；该解压副本按用户要求清理，不再继续解压。

在仓库根目录执行（Python 需要 PyYAML）：

```bash
EMILIA_RAW=/hpc_stor03/sjtu_home/hankun.wang/Datasets/Emilia_Dataset/raw
python3 scripts/build_emilia_mls_manifests.py --emilia-raw-root "$EMILIA_RAW" --emilia-languages EN ZH DE
python3 scripts/build_emilia_mls_manifests.py --emilia-raw-root "$EMILIA_RAW" --emilia-languages EN ZH DE --validate-only
```

`--validate-only` 检查全部清单路径、非空普通文件、唯一性、时长索引覆盖、
严格阈值、采样权重和噪声/RIR 配置。结果写入清单目录的 `validation.json`。
本次执行日志与 CPU 数据加载检查记录在 `outputs/emilia_mls_dnsmos_gt34/`。

## 本次检查结果

- 旧 transport 的 `unpacked/` 解压目录已全部删除，解压/删包进程已停止。
- 全部 8,692,286 条清单路径均为非空普通文件，无缺失；时长索引覆盖率 100%。
- 10 个来源均完成实际音频读取：80 条 24 kHz 检查和 10 条 16 kHz 检查；
  所有非空时长桶及两阶段在线退化 batch 检查通过。
- 10 项数据构建测试通过；两种 MoT 的 16/24 kHz、两阶段配置均正确继承当前清单。
