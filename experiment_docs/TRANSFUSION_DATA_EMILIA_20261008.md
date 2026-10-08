# Transfusion 数据整合，2026-10-08

状态：筛选、补分、ESC-50 下载、人声内容过滤和单机四进程实际数据加载验收全部完成。

## 最终采用的数据

当前训练入口为 `configs/transfusion/qwen3_06b_prefix.yaml` 及
`qwen3_06b_prefix_no_noisy.yaml`，均显式引用
`configs/transfusion/data_clean24k_ovrl340_emilia.yaml`。
完整 inventory 报告：`runs/transfusion_data_final_20261008/summary.json`。
所有小时数为实际音频时长，不是采样权重推算；采样权重设置为筛选后小时数，
来源内均匀抽取文件，没有另外设置语言比例。

| Clean 来源 | 语种 | 采用文件数 | 小时 |
| --- | --- | ---: | ---: |
| Emilia ZH | 中文 | 4,589,804 | 12,428.691291 |
| Emilia EN | 英语 | 3,603,911 | 10,390.585479 |
| Emilia JA | 日语 | 151,573 | 296.243224 |
| Emilia DE | 德语 | 108,959 | 294.434235 |
| Emilia FR | 法语 | 83,066 | 223.731408 |
| Emilia KO | 韩语 | 15,918 | 40.722898 |
| LibriTTS-R train | 英语朗读 | 61,326 | 167.529071 |
| DNS read speech | 英语朗读 | 59,495 | 106.832343 |
| VCTK | 多口音英语朗读 | 4,018 | 4.493812 |
| Expresso train | 英语表达性语音 | 814 | 1.135278 |
| DNS emotional | 英语情感语音；全部不达标 | 0 | 0 |
| DNS VocalSet | 演唱/发声；全部不达标，不计入英语 | 0 | 0 |
| **Clean 总计** | **6 个语种** | **8,678,884** | **23,954.399039** |

按语种汇总：中文 12,428.691291 h；英语 **10,670.575984 h**；日语 296.243224 h；
德语 294.434235 h；法语 223.731408 h；韩语 40.722898 h。
按 clean 类型：Emilia 自然语音 23,674.408535 h，旧朗读语音 278.855226 h，
Expresso 表达性语音 1.135278 h。旧 clean 共 **279.990504 h**。

| 噪声来源 | 输入文件数 | 类别排除 | 额外语音检测排除 | 采用文件数 | 采用小时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DNS noise | 63,810 | 7,689 | 1,780 | 54,341 | 150.832622 |
| DEMAND 48k | 288 | 176 | 16 | 96 | 8.000107 |
| ESC-50 | 2,000 | 320 | 32 | 1,648 | 2.288889 |
| **噪声总计** | **66,098** | **8,185** | **1,828** | **56,085** | **161.121618** |

噪声的逐文件理由、类别及检测结果在 `runs/nonvocal_noise_final_20261008/audit.jsonl`；
按来源及类别的时长在该目录的 `summary.json`。AudioSet 为多标签，DNS 的类别时长
可能重叠，不能把所有标签小时数再相加。ESC-50 的 42 个保留类别互斥。

DEMAND 保留 DKITCHEN、DWASHING、NRIVER、OOFFICE、STRAFFIC、TCAR，每个场景 16 个声道。
其 **8 h 是按独立 WAV 文件累计**；6 个场景各约 5 min，独立场景录音约 0.5 h。
会议、餐厅、人群活动、公共交通等 11 个场景按类别保守排除，覆盖远处交谈和广播；
DLIVING 由波形说话检测排除。
ESC-50 排除 crying_baby、sneezing、breathing、coughing、laughing、brushing_teeth、
snoring、drinking_sipping，共 8 类；脚步与拍手保留，但也检查背景说话声。
所有噪声均未做 DNSMOS 音质筛选。

RIR 单独保留 DNS RIR **60,248 条，16.788471 h**；这是脉冲响应 WAV 的累计时长，
不计入 clean 或噪声语料小时数。所有源音频原样保留，只更新采用清单。

## 旧 clean 质量覆盖

当前旧 clean 共 597,959 条，其中 339 条 Expresso conversational 缺少历史分数，
现已全部补齐，补分最大 OVRL 为 **3.3919614308**，通过数为 **0**。
最接近阈值的这条音频已整条用原 CPU ONNX 复核。
最终补分包含 8 条 CPU 参考、330 条验证后 CPU DSP + NPU CNN、1 条临界值 CPU 复核；
没有遗漏、重复或用旧诊断分数冒充补齐。
构建器要求旧 clean 全覆盖且分数有限；不再允许缺分条目被静默忽略。
LibriTTS-R、DNS read、VCTK、Expresso 的保留清单分别含 61,326、59,495、4,018、814 条。
Expresso 另外排除 1,315 条 dev/test 或共享录音、8 条跨 split 的 longform；
余下按 OVRL 阈值筛选，保留完整逐条 TSV 以供复查。

## 范围和规则

- 当前 Transfusion 的 24 kHz clean recipe：LibriTTS-R、DNS read、VCTK、Expresso、DNS emotional、DNS VocalSet。
- 新增 `CGY_WORK/dataset/sense_emilia_selected_20261005` 全部六语种；接受其既有 `dnsmos > 3.40` 筛选，不重新评分。时长使用 prepared 的修正后索引。
- 旧 clean 复用 `outputs/dnsmos_clean_speech/by_source/*/dnsmos.csv` 的 calibrated `OVRL`；缺失的 339 条 Expresso conversational 单独补算。
- 门槛严格为 `OVRL > 3.40`，不对情感、演唱、耳语等设置豁免。评分补全后不允许训练候选缺失分数。
- LibriTTS-R 仅 train；Expresso 排除官方 dev/test 和跨 train/eval 的整段 longform。
- 噪声新增 `ashraq/esc50`，并排除人声相关类别；噪声不使用 DNSMOS 门槛。RIR 独立统计。
- 当前 24 kHz recipe 不自动扩展为旧 Dream 的 18 来源 16 kHz recipe。历史配置保持可复现。

## 已执行或正在执行的诊断

全部任务使用同路径 home mount，固定 `pdgpu-sjtu-ai / szaic-mlops-npu-0004`。
只做数据准备和评分，没有模型训练或 checkpoint 更新。

| Parent job ID | 用途 | 镜像 | 资源 | 状态 |
| --- | --- | --- | --- | --- |
| job-179139197090543065650-chenguanyu | 初版全量 8,678,884 条 inventory、逐来源音频解码、spawn DataLoader | ascend-cfm-cann8.2-torch2.6 | 1 NPU、8 CPU、96G；batch 2、2 workers | Completed；18 个来源解码和 4 个真实 batch 通过；原清单启动开销偏大 |
| job-179139248723039083013-chenguanyu | 缺失 DNSMOS 评分 smoke 2 条；FP32 OM/CPU ONNX 数值比对 | eval-ascend-cann8.2-v2 | 1 NPU、4 CPU、32G；评分 batch 1 | Error；OM/ONNX 最大误差 0.0012116，触发校验 |
| job-179139286342074666056-chenguanyu | OM 补分、临界分数 CPU 复核 | eval-ascend-cann8.2-v2 | 1 NPU、4 CPU、32G | Stopped；保留中间结果后改为单机并行 |
| job-179139317316746916766-chenguanyu | 单 task 四进程 OM 补分 | eval-ascend-cann8.2-v2 | 4 NPU、16 CPU、64G | Error；发现 0.0061445 的 OM/ONNX 差异，停止采用 OM 补分 |
| job-179139363788413767144-chenguanyu | 原版 CPU ONNX 参考补分及精度诊断 | eval-ascend-cann8.2-v2 | 8 CPU、48G；预留 1 NPU | Stopped；保留已完成的 CPU 分数；原 CPU 每窗约 2 s，随后改为已验证的 CPU DSP + NPU CNN |
| job-179139477187970228319-chenguanyu | 剩余分数、逐音频抽窗比对、临界值 CPU 整条复核 | eval-ascend-cann8.2-v2 | 单 task 8 NPU、32 CPU、96G；每卡 batch 1 | Completed，12 m 3 s；合并后 339/339 条完整 |
| job-179139578367903290847-chenguanyu | 最终全量训练清单 + mmap + spawn 在线退化验证 | ascend-cfm-cann8.2-torch2.6 | 1 NPU、8 CPU、48G；batch 2、2 workers | Completed，1 m 14 s；18 来源 + 4 batch 通过，退出时 worker 有 C++ 提示，后续改为完整耗尽诊断 epoch |
| job-179139599880893889733-chenguanyu | 最终清单同机 4 进程读取、逐来源 clean/noise/RIR、有限 epoch 正常退出 | ascend-cfm-cann8.2-torch2.6 | 单 task 4 NPU、16 CPU、192G；每进程 batch 2、2 workers | Completed；四 rank 均通过，结果 `runs/transfusion_data_final_20261008/dataloader_four_rank*.json` |

镜像完整前缀均为 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:`。
任务的学习率、warmup、cond_drop_prob、cfg_strength、训练 update 均不适用。
DNSMOS 模型为 `evaluation/DNSMOS/sig_bak_ovr.onnx`，ATC FP32 OM 输出在
`runs/clean_dnsmos_completion_20261008/`；9.01 s 窗、1 s hop、逐窗多项式校准后平均。
双声道先取声道均值，与实际训练音频读取一致；不计算不参与筛选的 P808。
最终采用 `scores_cpu*.jsonl` 的 CPU 参考结果，以及 `scores_final*.jsonl` 的验证后补分。
`scores.jsonl` 和 `scores_shard*.jsonl` 是整网 OM 诊断，不进入最终质量筛选。
验证后路径保留原 ONNX 的 CPU 频谱子图 `input_1 -> adjusted_input6`，评分 CNN 子图
`adjusted_input6 -> Identity:0` 使用 NPU。频谱前端每窗约 0.012 s，而原 CPU CNN
每窗约 1.7–2 s。对 3 条真实音频的 9 个窗口，验证后 calibrated OVRL 与 CPU 的差异
低于 0.001；详见 `runs/clean_dnsmos_completion_20261008/split_probe.json`。

每条补分音频还对首/中/末三个窗口做 CPU 参考比对。距 3.40 不超过 0.01 的音频，
或参考差异偏大的音频，**整条全部窗口重新用 CPU 原版 ONNX 计算**，再执行严格阈值。
实际保护区取 `max(0.01, 5 * 该音频抽窗最大 OVRL 误差)`；抽窗误差 >0.003 也整条复算。
这些规则不放宽 OVRL 阈值。每条记录保存 backend、是否 CPU 复核、抽窗最大误差和最终分数。
新图通过 `onnx.utils.extract_model` 从同一个原模型提取；CNN 的 ATC 参数：
`--input_shape=adjusted_input6:1,1,900,161 --soc_version=Ascend910B4
--precision_mode=force_fp32 --op_select_implmode=high_precision_for_all`。

DNSMOS 校验文件 SHA256：原模型
`269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd`；CPU 前端
`cd548216f6ceaddb606656fa36ef4afbf70073dee34947459281d50bbee4b0ed`；CNN ONNX
`b02cfea36891a730f5dc9ad42ee36f2323d11c517206f3e4cff3a474c58d7e1f`；CNN OM
`7998c20ac69b9f200c4b432dca8190046a8f41e04b6b4a2c34bd3dc8ab3155ce`。

原清单构建耗时 103.81 s，worker 启动及 4 个 batch 耗时 622.00 s，主进程峰值 RSS 8.68 GiB。
为避免每个 worker 复制数百万个 Path，新增 SenSE `packed_paths_v1` mmap 清单支持；
Emilia 的 14 个分采样率索引位于 `runs/transfusion_emilia_packed_20261008/`。
原始 JSON 清单不变，索引的数量、随机条目、首尾条目、pickle 往返已核对；
每份索引序列化只有 186 bytes。最终单进程真实验证：清单加载 **3.02 s**，
worker 启动及四批读取 **46.64 s**，主进程峰值 RSS **2.23 GiB**。
检查覆盖 8,678,884 条清单的构建、所有 18 个 clean source 的真实解码与重采样、
两个 spawn worker 的在线退化，不是仅验证路径存在。
四进程验收每 rank 均覆盖同一完整 inventory、18 clean source、3 noise source 和 RIR，
读取 4 个 batch 后耗尽长度为 8 的诊断 epoch 并正常退出；没有 C++ 退出提示或 traceback。
各 rank 清单加载 2.99–3.03 s，worker 启动及四批读取 53.53–54.21 s，
主进程峰值 RSS 2.21–2.22 GiB。此处是数据链路验收，没有运行模型 forward/backward、
没有产生 checkpoint，不能把这些耗时当作完整模型训练速度。

噪声内容检查使用 AudioSet ontology/三份官方标签表、DNS 已验证文件名类别、可匹配的
FSD50K 标签、ESC-50 官方类别表以及 DEMAND 官方场景说明；补充 Silero ONNX 检测
剩余音频的说话声。检测前下混、重采样至 16 kHz、峰值归一至 0.95；连续至少
256 ms 的帧概率 >=0.5 即排除整条音频。它不是音质筛选，也不能保证检出所有极轻或
未标注的人声事件。脚步和拍手不属于主动排除类别，仍会检查其背景说话声。

初版未补全评分的构建结果保留在 `runs/transfusion_data_ovrl340_emilia_20261008/`，
不是最终交付。构建脚本为 `scripts/build_transfusion_clean_data.py`，
补分脚本为 `scripts/complete_clean_dnsmos.py`，实际 loader 验证脚本为
`scripts/verify_transfusion_data.py`。

数据目录均位于 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/`。
ESC-50 下载固定 Hugging Face commit `e3e2a63ffff66b9a9735524551e3818e96af03ee`，
原始 parquet 和官方类别表保存在 `ESC-50/`；AudioSet ontology/标签和 DEMAND 原始说明
保存在 `noise_labels_20261008/`。

ESC-50 两分片已验证源站 LFS SHA256：
`01fafd618bad0813b1c844466c35d0aea4ee02aeb0ffcde6e012ca48dcd38dbb`、
`57786179368a444868a98430314ce762876e170bed9636845773762b9e3ad62d`。
完整提取 2,000 条、10,000 秒、44.1 kHz；逐条类别与官方 `esc50.csv` 一致。
下载不完整的旧尝试保留为 `.parquet.incomplete`，不参与读取；原始完整 parquet、下载分段、
原始全部 WAV 和原始 LICENSE/README 均保留。

噪声脚本为 `scripts/prepare_nonvocal_noise.py`，本地隔离环境
`/tmp/transfusion-data-20261008-venv` 使用 ONNX Runtime 1.23.2、SciPy 1.15.3、PyArrow 25.0.1；
Silero 模型 hash 写入最终噪声 summary。按元数据和全音频检测筛除，
原始 66,098 条均有审计记录，56,085 条采用清单与审计精确一致。
旧 clean 的采用 TSV 也已逐条验证 OVRL >3.40、原始采样率 >=24 kHz，
两份当前训练 YAML 指向相同最终数据配置，14 份 Emilia mmap 索引引用原始清单并保存其 SHA256。

架构与训练参数见 [Transfusion 说明](../docs/TRANSFUSION_GSE.md)。
