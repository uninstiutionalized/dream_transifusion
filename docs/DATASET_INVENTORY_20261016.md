# 当前数据集总览

更新时间：2026-10-29（新增 ERT 三指标子集登记，生产训练入口未变）。本文区分“当前生产训练入口”“本地已有但未接入的语料/噪声”和“评测数据”。路径均为宿主机绝对路径；完整的逐目录扫描表仍见 [DATASETS.md](DATASETS.md)。

## 后续训练固定配方（2026-10-18）

新的 CFM、Bridge 和 Transfusion 训练入口统一使用
[`configs/data/emilia_ovrl340_noise_full.yaml`](../configs/data/emilia_ovrl340_noise_full.yaml)。
该入口只包含 Emilia clean、DNS/DEMAND/ESC-US/Sound of Traffic 噪声和 DNS RIR：

| 角色 | 数据 | 规模 | 规则 |
| --- | --- | ---: | --- |
| clean | Emilia selected，6 语种 | 8,553,229 条 / 23,674.391855 h | DNSMOS calibrated OVRL > 3.40，0.5–30 s |
| noise | DNS | 54,341 条 / 150.832622 h | 既有人声标签 + Silero VAD 清单 |
| noise | DEMAND 48 kHz | 96 条 / 8.000107 h | 人声场景排除 + Silero VAD 清单 |
| noise | ESC-US | 210,651 条 / 292.570833 h | 明确 speech/voice/talking 等元数据排除 |
| noise | Sound of Traffic loc1–loc6 | 15,013 条 / 250.216667 h | 交通现场录音清单；当前 manifest 未做波形 VAD 认证 |
| RIR | DNS RIR | 60,248 条 / 16.788471 h | 唯一 RIR 来源 |

统一噪声 manifest 为
`dataset/noise_full_20261015/noise_all_no_esc50.json`，明确排除 ESC-50。
源数据仍保留在磁盘，其他数据配方已移到 `configs/data/archive/`，仅供历史实验复现，
不得作为新训练入口。机器可读登记见
[`configs/data/dataset_registry.yaml`](../configs/data/dataset_registry.yaml)。

## 2026-10-16 之前的生产配方（历史归档）

当前 Transfusion 和 CFM 的生产 clean 入口是
`configs/data/emilia_mls_ovrl340_duration_lang721.yaml`，只使用 Emilia 和 MLS：

| 数据源 | 文件数 | 时长 | 原始采样率 | 语种/类别 | 当前规则 |
| --- | ---: | ---: | --- | --- | --- |
| Emilia selected | 8,553,229 | 23,674.391854 h | 24/32/44.1 kHz | zh、en、de、fr、ja、ko；in-the-wild speech | 数据包已按 DNSMOS OVRL > 3.40 筛好，直接复用；原始时长索引保留 0.5–30 s |
| MLS train | 389,612 | 1,614.289555 h | 16 kHz | de、nl、fr、es、it、pt、pl；ordinary speech | calibrated DNSMOS OVRL > 3.40；原始时长保留 0.5–30 s |
| **合计** | **8,942,841** | **25,288.681410 h** | — | — | — |

路径分别为：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS
```

新训练按 CFM 的 `dynamic_frames` 采样：14 个 Emilia source 的 weight 是 canonical
duration index 中的保留时长（小时），按 source 加权、有放回抽取，再按
`min(duration, 10 s)` 动态分桶组 batch 并随机打乱。单条音频最多随机裁取 10 s，
10 s 是上限而不是固定填充长度；不再使用历史 English:Chinese:其它 `7:2:1` 条数比例。
按语言汇总后的时长约为 `de 294.434 h`、`en 10390.585 h`、`fr 223.731 h`、
`ja 296.243 h`、`ko 40.723 h`、`zh 12428.675 h`。

### 当前噪声与 RIR

历史生产配置曾使用 DNS + DEMAND + ESC-50。按最新要求，ESC-50 不进入新的
总噪声池；新的总清单保留此前已接入的 DNS/DEMAND，并加入过滤后的 ESC-US 与
Sound of Traffic：

| 来源 | 文件数 | 时长 | 原始采样率 | 状态 |
| --- | ---: | ---: | --- | --- |
| DNS Challenge fullband（去人声采用清单） | 54,341 | 150.832622 h | 48 kHz | 已接入 |
| DEMAND 48 kHz（采用清单） | 96 | 8.000107 h | 48 kHz | 已接入 |
| ESC-US（明确 speech 元数据过滤后） | 210,651 | 292.570833 h | 44.1 kHz | 已加入新总清单 |
| Sound of Traffic（loc1–loc6） | 15,013 | 250.216667 h | 16 kHz、4 通道 | 已加入新总清单 |
| **新总噪声池（不含 ESC-50）** | **280,101** | **701.620229 h** | — | 已生成统一 manifest |
| 历史 ESC-50（过滤 `Human_voice` 后） | 1,648 | 2.288889 h | 44.1 kHz | 不纳入新总清单 |
| DNS RIR | 60,248 | 16.788471 h | 48 kHz | 已接入，单独作为混响脉冲响应 |

历史配置入口：`configs/data/emilia_mls_ovrl340_duration_lang721.yaml`。新总噪声清单为
`dataset/noise_full_20261015/noise_all_no_esc50.json`；组件清单仍保留在各自目录，
RIR 清单位于 `runs/sense_cfm_data_index/`。

## 本地已有但当前生产入口未使用的数据

### Clean / 表达性语音

这些数据仍保留在磁盘或历史清单中，可用于旧实验、SE 或 ASR 对照；它们不会自动加入当前 Emilia+MLS 训练：

| 数据集 | 文件数 | 时长 | 采样率 | 用途/备注 |
| --- | ---: | ---: | --- | --- |
| LibriTTS-R | 374,999 | 583.1 h | 24 kHz | 朗读 clean；ASR 训练只用 train 三个 split |
| DNS Challenge read speech | 186,743 | 245.0 h | 48 kHz | 旧 clean 候选，已做 OVRL 筛选的历史版本另存 |
| VCTK | 44,283 | 41.5 h | 48 kHz | 英语录音室语音 |
| Expresso | 11,954 | 42.4 h | 48 kHz | read/conversational、多种表达风格；当前旧 SE 清单主要用 read |
| AISHELL-3 train | 63,262 | 63.2 h | 44.1 kHz | 中文录音室朗读 |
| ESD | 35,000 | 29.1 h | 16 kHz | 中英文情感语音，未进入当前 clean 训练池 |
| LJSpeech | 13,100 | 23.9 h | 22.05 kHz | 单说话人英语朗读 |
| DNS emotional / VocalSet | 187 / 99 | 0.07 / 0.06 h | 48 kHz | 情感/歌唱片段；历史 OVRL 规则下未保留 |
| SeniorTalk clean 子集 | 47,269 | 29.9 h | 多为 16 kHz | 来自 URGENT 预仿真 train clean |
| EARS clean 子集 | 8,553 | 17.6 h | 多采样率 | 来自 URGENT 预仿真 train clean |

### 未接入的噪声候选

| 数据集 | 本地规模 | 当前状态 |
| --- | --- | --- |
| FSD50K | 51,197 条 / 108.6 h | 有全量和去 `Human_voice` 清单，当前生产配置未接入 |
| WHAM! | 28,000 条 / 81.7 h | 已下载，当前配置未接入；train-only 清单为 20,000 条 / 58.0 h |
| MusicCaps | 5,515 条 / 15.3 h | 可作音乐/非语音干扰，当前未接入 |
| RIRS_NOISES | pointsource 843 条 / 5.9 h；isotropic noise 92 条 / 0.76 h | 与 RIR 分开管理，避免把 RIR 文件当噪声 |
| ESC-US、Sound of Traffic | 已下载、校验并整理 | 已加入新总噪声清单；旧配置尚未自动改写 |

新总噪声清单明确不含 ESC-50，合计 701.620229 小时。旧实验配置和历史 runs
仍保持原样，避免改变已有实验的可复现性。

## ASR / 对齐数据

这些数据用于 ASR、语义对齐或文本/音频验证，不等同于当前 Transfusion clean 训练池：

| 数据集 | 训练规模 | 主要信息 |
| --- | --- | --- |
| Common Voice 15.0 en | train 1,069,734 条 / 约 1,688.3 h | 48 kHz MP3，英语自然朗读；有 train/dev/test |
| GigaSpeech XS | 9,389 条 / 约 10.0 h | 16 kHz，含 podcast/公开视频，天然带噪，不作为 clean |
| MLS 各语言 | 仅 train 用于 ASR | 16 kHz FLAC；文本为小写、少标点 |
| LibriTTS-R | train 354,693 条 / 552.6 h | 24 kHz，标准 LibriTTS 文本 |
| VCTK、ESD、AISHELL-3、Expresso read | 见上表 | 有文本配对，可用于 ASR/模态对齐的独立实验 |

## 评测数据

- URGENT 2026 Track-1 nonblind：`dataset/urgent2026_test/track1/nonblind_test_noisy`，固定 1,023 条 noisy 音频，用于 DNSMOS、P808、ASR/CAcc 等评测。
- AATC 2025：`dataset/aatc_testset_v1_release/{clean,noisy}`，用于另一套增强评测。
- URGENT 预仿真 train clean/noisy：`dataset/urgent26_track1_universal_se/`，只用于训练/对照数据链路，不替代 nonblind 测试集。

## 新增 Emilia ERT 元数据

从国内镜像 `https://hf-mirror.com/datasets/AudioCC-Lab/Emilia_ERT/resolve/main/metrics.scp`
只下载了 `metrics.scp`，没有下载 666 个音频 TAR。目标路径为：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/Emilia_ERT/metrics.scp
```

该发布版 README 给出的元数据规模为 9,310,186 条、26,133.85 h、六种语言。`metrics.scp` 是 TAB 分隔的 34 列表格，包含 `uid`、采样率、时长、transcript、DNSMOS、UTMOS、NISQA、SIGMOS 以及 SED/说话人统计等字段；`path` 是 TAR 内 MP3 payload 的相对路径、偏移和长度。它是独立的 Emilia ERT 发布版，当前没有接入 Emilia+MLS 训练配置，也不能把它与本地 Emilia selected 清单直接合并而不做 UID/音频来源审计。

重新下载并校验：文件大小 `6,134,693,898` bytes，SHA256 为
`682b1e7ed1bdf7ab39df1c072a59eb8caa059ea887e29abcd19a521b872bd7e4`；首行解析为 34 列，
共 9,310,186 条记录。原先含零填充的版本保留为
`metrics.scp.incomplete_20261016`，不再作为数据源。

UID 对齐审计见：[EMILIA_ERT_UID_ALIGNMENT_20261016.md](EMILIA_ERT_UID_ALIGNMENT_20261016.md)。

### 2026-10-29 三指标质量子集

按 ERT 的 `dnsmos > 3.4 AND utmos > 3 AND nisqa > 3` 严格筛选，
全量合格 **3,013,988 条 / 8,485.711843 h**；已对齐本地音频的可用子集为
**2,740,031 条 / 7,753.975732 h**。
输出位于 `dataset/Emilia_ERT/quality_dnsmos_gt3p4_utmos_gt3_nisqa_gt3_20261029/`，
含独立 JSONL、按语言/采样率分组的文件清单及来源/验证统计，音频引用原目录。
统计保留完整片段时长，训练的 10 秒裁剪另外执行。
语言明细、路径与复现命令见 [子集说明](EMILIA_ERT_QUALITY_SUBSET_20261029.md)。

## 规范入口

- 当前训练配置：`configs/data/emilia_ovrl340_noise_full.yaml`
- 当前数据登记：`configs/data/dataset_registry.yaml`
- 当前 Emilia 审计：`dataset/sense_emilia_selected_20261005/metadata/summary.json`
- 当前噪声审计：`dataset/noise_full_20261015/noise_all_no_esc50.json`
- 逐目录库存与 ASR split 说明：[DATASETS.md](DATASETS.md)
- 语言抽样规则：[TRANSFUSION_LANGUAGE_SAMPLING_20261008.md](../experiment_docs/TRANSFUSION_LANGUAGE_SAMPLING_20261008.md)
- 时长筛选规则：[TRANSFUSION_CLEAN_DURATION_20261008.md](../experiment_docs/TRANSFUSION_CLEAN_DURATION_20261008.md)
