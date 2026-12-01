# 外部语音增强基线

这里保存本项目的Ascend适配入口、环境清单与100ms增量推理工具。官方完整源码、checkpoint和音频是本地下载资产，不随本仓库发布。

| 目录/脚本 | 用途 |
|---|---|
| `run_metis_se_urgent.py` | Amphion Metis-SE的URGENT推理 |
| `run_bsrnn_flow_urgent.py`、`run_gap_urgenet_urgent.py` | URGENT2026 challenge基线推理 |
| `mamba_compat.py` | 本地Mamba兼容实现 |
| `environments/` | Conda依赖清单和部分冻结版本记录 |
| `streaming/` | RT-SEMamba、Stream.FM、Realtime RE-USE等有状态100ms增量推理、数值一致性和延迟检查 |
| `run_local_baseline_evals.py`、`summarize_urgent_baselines.py` | 本地质量/ASR评分和汇总 |
| `sources/`、`reuse/`、`realtime_reuse/`、`semamba/`、`rt-semamba/`等 | 本地上游源码checkout，需单独准备 |
| `weights/`、`weights_hf/`、`runs/` | 本地权重和输出，不纳入Git |

来源、下载地址、权重和本地适配记录见[来源登记](../experiment_docs/GSE_BASELINE_SOURCES_20261126.md)、[Metis/BSRNN/GAP](../experiment_docs/GSE_METIS_BSRNN_GAP_URGENT_20261126.md)。这些适配脚本依赖本地上游源码及其已记录修补，单独克隆本仓库并不包含完整运行环境。

推理协议见[100ms流式说明](../docs/GSE_STREAMING_100MS.md)，历史结果与覆盖数见[指标索引](../experiment_docs/inventory_20261130/METRICS.md)。10s离线切块、RT-SEMamba原有2s切块和100ms增量流式分别报告。流式DSP前端保持已验证的CPU实现，模型计算在NPU。
