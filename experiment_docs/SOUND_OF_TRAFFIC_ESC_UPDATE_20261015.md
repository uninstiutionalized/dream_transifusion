# 噪声库更正与补充（2026-10-15）

## 更正结论

用户转述作者确认：SenSE 使用的不仅是 ESC-50，还有完整 ESC 数据及一些
Sound of Traffic 数据。因此历史 ESC-50 子集不能代表论文全部 ESC 噪声来源。
下载完整公开数据也不等于已确认作者具体使用了其中哪些文件。

官方 ESC 发行页为 <https://doi.org/10.7910/DVN/YDEPUT>，包含 ESC-50、其子集
ESC-10，以及约 250,000 条未标注 5 秒片段的 **ESC-US**（约 347 小时，最终以
本地文件头统计为准）。不能把 ESC-50 的 2,000 条（2.777778 小时）称为全量 ESC。
本机已有全部 ESC-50 音频及 `dataset/ESC-50/esc50_full.json`。
用户明确确认 full 范围为 **ESC-US + ESC-50 的完整数据**。ESC-US 官方 26 个
归档（包含 `00` 元数据包）共 28,569,817,618 字节，已开始下载；以源站 MD5
校验，之后检查每个包内的音频数量和文件头。ESC-10 不作为独立新来源重复加入。
ESC-US 官方 README 说明格式为 44.1 kHz 单声道 Ogg/Vorbis，许可为 CC BY-NC 3.0。

用户要求先完成下载，之后只使用 full，不增加 full/nonvocal 配置开关。历史
去人声清单与已有实验快照保留，不据此改写历史实验。

后续明确补充：ESC-US 进入最终噪声池前，只按 `ESC-US.csv` 的 Tags/Description
排除明确出现 `speech`、`voice`、`talking`、`conversation`、`spoken`、
`announcement`（含复数形式）的源录音及其 5 秒切片。`people`、`human`、
`crowd`、`market`、`street` 等场景词不排除，也不运行 VAD。整理脚本会同时保留
未过滤的 `esc_us_full.json` 作为审计清单，并生成 `esc_us_no_speech.json`；最终
`noise_full_20261015/esc_full.json` 使用后者，不增加训练配置开关。

## Sound of Traffic

确认的数据集是 Interspeech 2024 的 **Sound of Traffic: A Dataset for Acoustic
Traffic Identification and Counting**，论文页面给出的公开数据地址为：

- 开发/现场录音集：<https://zenodo.org/records/10700792>（DOI
  `10.5281/zenodo.10700792`）；
- 评测现场录音集：<https://zenodo.org/records/11209838>（DOI
  `10.5281/zenodo.11209838`）；
- 论文页面：<https://www.isca-archive.org/interspeech_2024/ghaffarzadegan24_interspeech.html>。

Zenodo 开发记录的 `loc1`–`loc6` 是六个地点的多通道真实交通现场录音。
[DCASE 官方说明](https://dcase.community/challenge2024/task-acoustic-based-traffic-monitoring)
给出开发集 train 7,294 条、validation 7,705 条，每条一分钟，合计
**249.983333 小时**；evaluation 另有 9,887 条，约 164.783333 小时。
约 415 小时是开发与评测集合计，不能当作开发集的时长。
录音为四通道，统计录音时长时每个文件只计一次，不能再乘四。
当前下载开发集 24 个分卷，共 43,911,696,529 字节；不自动加入官方 evaluation。
开发记录同时提供 `engine-sounds.zip` 和 `simulation.zip`；这两项是
交通计数任务的发动机/仿真素材，不作为噪声池。Zenodo 元数据没有给出独立的音频许可
字段，因此这里只记录其公开可下载来源，不擅自标注 CC 许可；随附的软件仓库是 GPL-3.0，
不等同于音频数据许可。

当前下载目录：

```text
dataset/Sound_of_Traffic/zenodo_10700792_raw/
```

下载清单和校验信息由 `scripts/download_sound_of_traffic.py` 写入
`zenodo_10700792_development_manifest.json`。下载完成后，使用
`scripts/extract_sound_of_traffic.py` 合并分卷 ZIP 并提取六个地点的现场录音；脚本会先
校验每个分卷的文件大小和源站 MD5，解压时检查 ZIP CRC。下载任务启动于
2026-10-15，日志为
`dataset/Sound_of_Traffic/download_development.log`。

截至本次记录，下载仍在进行；仅 `loc2.zip` 和 `loc4.zip` 已验证并解压。
成功标志是 `zenodo_10700792_verified.json`；全部六个地点解压成功后才生成
`sound_of_traffic_field.json`。磁盘上出现分卷文件或文件具有预期大小，不代表下载完成。

## 持久下载与自动整理

三个独立 tmux 会话（不涉及训练/NPU 任务）：

- `noise_download_20261015`：Sound of Traffic 下载。
- `esc_us_download_20261015`：ESC-US 下载。
- `noise_prepare_20261015`：等待上述下载结束，必要时续传重试，校验、解压并建立 full 清单。

整理入口：`scripts/finish_full_noise_downloads.py`。各数据集使用文件锁，避免多个
下载进程同时写同一文件；确认 MD5 失败的归档保留为 `.checksum_failed.*` 后重新下载。
失败会记录错误，不会把不完整数据标为可用。

路径均相对于 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/`：

| 内容 | 路径 |
| --- | --- |
| ESC-US 原包与源站清单 | `dataset/ESC-US/raw/`、`dataset/ESC-US/source_manifest.json` |
| ESC-US 下载日志 | `dataset/Sound_of_Traffic/download_esc_us.log` |
| Sound of Traffic 下载日志 | `dataset/Sound_of_Traffic/download_development.log` |
| 自动整理日志 | `dataset/Sound_of_Traffic/prepare_full_noise.log` |
| 机器可读整理状态 | `dataset/noise_full_20261015/status.json` |
| 最终 ESC 清单（ESC-US 明确 speech 元数据过滤后 + 完整 ESC-50） | `dataset/noise_full_20261015/esc_full.json` |
| 新总噪声清单（DNS + DEMAND + 过滤后的 ESC-US + Sound of Traffic，不含 ESC-50） | `dataset/noise_full_20261015/noise_all_no_esc50.json` |
| ESC-US 全量审计清单 | `dataset/ESC-US/esc_us_full.json` |
| ESC-US 明确 speech 过滤清单 | `dataset/ESC-US/esc_us_no_speech.json` |
| 完整开发集交通录音清单（成功后生成） | `dataset/Sound_of_Traffic/sound_of_traffic_field.json` |

只有 `status.json` 中 `complete: true` 且两个来源均有实测条数/时长才表示全部就绪。
ESC-US 全量审计清单应有 250,000 条；最终 ESC 清单的条数以明确 speech 元数据
过滤后的实际数量加上 2,000 条完整 ESC-50 为准，保留两套来源目录；不创建
full/nonvocal 选择开关。

## 当前训练口径

新总噪声清单已经生成，使用 DNS/DEMAND 的历史过滤清单、过滤后的 ESC-US 和
Sound of Traffic，实测合计 280,101 条、701.620229 小时；ESC-50 明确排除。
历史训练配置和 runs 快照暂不改写，后续实验可显式引用该 manifest。

另见[作者关于训练数据筛选的澄清](SENSE_DATA_FILTERING_CLARIFICATION_20261015.md)：
没有执行额外字符或 ASR/WER/CER 筛选。
