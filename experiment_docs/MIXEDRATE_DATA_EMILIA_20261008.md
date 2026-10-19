# 2026-10-08：Emilia 接回旧混合采样率采样器

本记录替代当前 Transfusion 配方的 clean24k 数据范围；此前的
[24 kHz 数据整理记录](TRANSFUSION_DATA_EMILIA_20261008.md)保留用于复现。
数据根为 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset`。

## 当前入口与统计口径

- 数据配置：[mixedrate_ovrl340_emilia.yaml](../configs/data/archive/mixedrate_ovrl340_emilia.yaml)。
- 当前模型入口：[prefix](../configs/transfusion/qwen3_06b_prefix.yaml)、
  [prefix_no_noisy](../configs/transfusion/qwen3_06b_prefix_no_noisy.yaml)。
- 完整清单、采用明细、分数与文件 hash：
  `runs/mixedrate_training_data_20261008/summary.json`、`*.retained.tsv`、`*.json`、`packed/`。
- 构建脚本：`scripts/build_mixedrate_training_data.py`。重建必须使用新的 `--output`
  和 `--config-output`，避免覆盖既有结果。
- 旧语料时长来自 DNSMOS CSV 的 `len_in_sec`，这是评分时 16 kHz 音频长度；
  CSV 的 `sr=16000` **不代表原始文件采样率**。与原始 header 统计可有毫秒级舍入差异。
  Emilia 使用上一轮已核对的原始 duration index。

## 最终组成

| 类别 | 文件数 | 小时 |
| --- | ---: | ---: |
| 旧普通 speech，严格 OVRL > 3.40 | 523,988 | 1,908.094967 |
| Emilia，原包已筛好，原样接入 | 8,553,231 | 23,674.408535 |
| 以上已通过严格质量门槛的小计 | 9,077,219 | 25,582.503502 |
| 旧情感/表达性来源，暂保留原采用成员 | 51,210 | 51.726755 |
| 旧 VocalSet，演唱/发声/少量 spoken，单列待定 | 99 | 0.059641 |
| 当前 clean 采样池合计 | 9,128,528 | 25,634.289898 |
| 现有无明显人声噪声池，保持不变 | 56,085 | 161.121618 |
| RIR，单列，不计入 clean/noise 音频时长 | 60,248 | 16.788471 |

严格筛选只使用 calibrated `OVRL > 3.40`，不采用 raw OVRL，不把等于 3.40 算作通过，
不增加 SIG/BAK 门槛。18 个旧来源全部具有历史评分，逐来源检查完整覆盖、重复条目和非有限值，
本轮不需补跑 DNSMOS。LibriTTS-R 排除 dev/test，MLS、AISHELL-3 继续使用原训练目录。
普通 speech 从原始来源清单重建，不叠加旧的不同 DNSMOS 规则。

Emilia 的 6 种语言、14 个采样率分片保持成员和已有 mmap 索引不变，检查 canonical
manifest 的 SHA256 与 packed descriptor 一致；没有重新评分或重新筛选。

## 旧普通 speech 的严格筛选结果

| 来源 | 文件数 | 小时 |
| --- | ---: | ---: |
| LibriTTS-R | 61,326 | 167.529185 |
| DNS read speech | 59,495 | 106.832464 |
| VCTK | 4,018 | 4.493836 |
| SeniorTalk | 165 | 0.209995 |
| LJSpeech | 4,104 | 8.582734 |
| AISHELL-3 | 5,268 | 6.157198 |
| MLS German | 150,555 | 625.989910 |
| MLS Dutch | 29,585 | 121.591011 |
| MLS French | 83,570 | 346.141691 |
| MLS Spanish | 89,766 | 370.467183 |
| MLS Italian | 20,618 | 85.498337 |
| MLS Portuguese | 5,397 | 22.940073 |
| MLS Polish | 10,121 | 41.661350 |

MLS 合计 389,612 条、1,614.289555 小时，不再因旧 clean24k 入口而整批缺席。
Common Voice 和 GigaSpeech 属于原 ASR 侧清单，不是旧 18 个 SE clean 来源，本轮没有扩大到这些库存。

## 情感/表达性数据：旧配方实际采用量

基线取自 `configs/data/en_zh_mls_612_v2.yaml` 引用的
`configs/manifests/dnsmos_filtered/*.json`，不是磁盘上整个数据集的库存。
本次保留这些清单的精确成员，**没有应用新的 3.40 门槛，也没有恢复旧规则曾经删除的文件**。
下一步筛选规则等待用户决定；下面几个来源包含中性语音，不能把其全部时长都叫作情绪语音。

| 来源 | 原始来源文件数 | 旧配方已采用文件数 | 旧配方已采用小时 |
| --- | ---: | ---: | ---: |
| ESD | 35,000 | 33,761 | 28.172042 |
| Expresso read | 11,615 | 10,271 | 9.735781 |
| URGENT EARS clean 子集 | 8,553 | 6,991 | 13.747611 |
| DNS emotional | 187 | 187 | 0.071322 |
| VocalSet（另列） | 99 | 99 | 0.059641 |

ESD 已正确拆成中文 16,964 条、15.224764 小时，以及英文 16,797 条、12.947278 小时；
不再标成 mixed 后混进英语分组。

| ESD 风格 | 中文条数 | 中文小时 | 英文条数 | 英文小时 |
| --- | ---: | ---: | ---: | ---: |
| Angry | 3,277 | 2.450175 | 3,378 | 2.626516 |
| Happy | 3,424 | 2.698552 | 3,270 | 2.471662 |
| Neutral | 3,498 | 3.134765 | 3,466 | 2.503267 |
| Sad | 3,391 | 3.830360 | 3,473 | 2.877239 |
| Surprise | 3,374 | 3.110912 | 3,210 | 2.468593 |

| Expresso 风格 | 条数 | 小时 |
| --- | ---: | ---: |
| default | 2,073 | 1.574390 |
| confused | 1,383 | 1.426282 |
| happy | 1,307 | 1.075219 |
| sad | 1,341 | 1.202764 |
| enunciated | 1,403 | 1.784011 |
| laughing | 1,386 | 1.433913 |
| whisper | 1,367 | 1.182965 |
| singing | 11 | 0.056237 |

DNS emotional 包含 ANG 47、DIS 33、FEA 40、HAP 36、NEU 20、SAD 11 条；
各类时长保存在 summary 的 `pending_baseline[].by_style`。
EARS 本地采用清单没有可靠的情绪/风格标签，先按整个来源单列；不凭匿名 fileid 猜测。
VocalSet 语言标记为 `und`，避免把无语言演唱算作英文 speech。
本地 IEMOCAP、RAVDESS、SAVEE 不在这份旧 SE clean 配方中，本轮未新增。

## 当前 clean 按语种合计（含待定来源）

| 语种 | 文件数 | 小时 |
| --- | ---: | ---: |
| 中文 zh | 4,612,036 | 12,450.073253 |
| 英文 en | 3,767,265 | 10,714.735684 |
| 德文 de | 259,514 | 920.424145 |
| 法文 fr | 166,636 | 569.873099 |
| 西班牙文 es | 89,766 | 370.467183 |
| 日文 ja | 151,573 | 296.243224 |
| 荷兰文 nl | 29,585 | 121.591011 |
| 意大利文 it | 20,618 | 85.498337 |
| 波兰文 pl | 10,121 | 41.661350 |
| 韩文 ko | 15,918 | 40.722898 |
| 葡萄牙文 pt | 5,397 | 22.940073 |
| VocalSet und | 99 | 0.059641 |

## 采样与训练接线

`data.loader: legacy_pairs` 使用仓库原有 `HeterogeneousCleanDataset`、`FileListSource`、
`PairCollator` 与 `AudioDegraderV2`。`min_original_sample_rate: 0` 取消旧 24 kHz 来源门槛，
原始音频按实际 header 解码后统一重采样至模型要求的 24 kHz，保持 100 维 Mel/声码器。
原始采样率随 metadata 传到退化器：低于目标采样率时不追加 lowpass/downsample 退化。
上采样不会恢复原素材缺失的高频。

采用当前配方的来源时长权重，来源内部均匀抽文件；不新加语种均衡，
不恢复早期 6:1:2 分组权重。可变长度、最大 10 s、每批 2 条、2 个 spawn worker、
prefetch 2 保持当前设置，当前 Transfusion 路径未启用长度分桶。
新配置可供旧 `create_pair_dataloader` 直接读取；若给其他启用长度分桶的旧训练入口使用，
仍需为所有新来源准备对应 duration buckets，不能直接沿用缺少 Emilia 的旧 duration 目录。

清单读取新增 `packed_paths_v1` 支持，旧 JSON 清单仍兼容。所有本轮旧来源和 Emilia
用只读 mmap 索引按需取路径，worker 仅 pickle 描述文件路径。
普通语音的分数、时长、文件列表和新 packed 二进制索引已经逐条相互核对。
情感来源的恢复集合已与旧采用集合逐条比对相等。

噪声/RIR 完全引用上一轮的相同 filelist：DNS noise 150.832622 h、DEMAND 8.000107 h、
ESC-50 2.288889 h；不重新筛分，不增加其他噪声库。
本轮数据整理验收时使用 `configs/sense_cfm_ascend/v2_unified.yaml`。
随后按用户要求，当前训练入口已接回 balanced/hard 两阶段，详见
[两阶段接入记录](TRANSFUSION_TWO_STAGE_20261008.md)；本页数据清单与筛选统计不变。

当时的输出目录为 `runs/transfusion_qwen3_06b_prefix_joint_mixedrate340` 和
`runs/transfusion_qwen3_06b_prefix_no_noisy_joint_mixedrate340`，对应 `*_unified_data.yaml` 复现配置。
此前 24 kHz 配方保存在 `qwen3_06b_prefix*_clean24k_data.yaml`；
更早的 `*_legacy_data.yaml`、CFM/Bridge 配置也保留。

## Ascend 数据链路验证

镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`，
节点 `szaic-mlops-npu-0004`，用户 home 按同一绝对路径挂载。
数据验证不加载模型，LR、warmup、cond_drop_prob、cfg_strength、checkpoint、采样步数均不适用，
训练 update=0；batch=2，每进程读取长度为 8 的诊断 epoch（4 个 batch），workers=2。

| 验证 | Parent job ID | NPU | 状态 | 输出 |
| --- | --- | ---: | --- | --- |
| 首次单进程与回归测试 | job-179141801472094868762-chenguanyu | 1 | 28 项测试、所有来源和 4 batch 通过；报告 JSON 序列化失败 | 未落盘；日志保存在该 job |
| 单进程报告修复复验 | job-179141820603178443578-chenguanyu | 1 | 完成，status=ok | `runs/mixedrate_training_data_20261008/loader_single.json` |
| 同 task 四进程并发读取 | job-179141831643504592852-chenguanyu | 4 | 完成，4 个 rank 均 status=ok | `runs/mixedrate_training_data_20261008/loader_four_rank{0,1,2,3}.json` |

首次验证失败发生在验收报告写出：旧采样器 crop metadata 含 `padding_mask` Tensor。
已将报告中 Tensor 转为 shape/dtype/nonzero 摘要，数据加载器和训练 batch 不变，复验已通过。
单进程清单加载 4.88 s，spawn worker 启动及四批读取 39.71 s，主进程峰值 RSS 2.12 GiB。
实际解码检查覆盖 16、22.05、24、32、44.1、48 kHz 来源；
MLS/ESD/SeniorTalk 的低采样率输入与 LJSpeech 的 22.05 kHz 输入均能进入同一 24 kHz batch。
四进程采用 `accelerate launch --multi_gpu --num_machines 1 --num_processes 4`
在单个 VC task 内运行；用于并发数据访问验证，不涉及 DDP 梯度同步。
VC 核对为一个 task、同一节点、4 张 NPU，4 份报告 hostname 一致且 world_size=4。
每 rank 清单加载 4.97–4.99 s，spawn worker 启动及四批读取 42.18–44.71 s，
主进程峰值 RSS 2.11–2.12 GiB。33 个 clean 来源、全部 4 个辅助来源、
训练初始化验证音频、每 rank 4 个 batch 全部通过；任务正常 Completed。

验证脚本 `scripts/verify_transfusion_data.py` 逐一解码 33 个 clean 来源及所有 noise/RIR 来源，
检查实际重采样、张量形状/有限值、mmap spawn 序列化，以及低原始采样率下的 300 个退化计划。
该验证不等于模型 forward/backward 性能测试，不将其耗时宣称为训练速度。
