# Sense 论文在线 CFM：Emilia + ESC-US/Sound of Traffic 全噪声复现

## 配方

- 配置：`SenSE/src/sense/configs/SenSE_CFM_Paper_Online_Emilia_ESCUS_Traffic_614400.yaml`
- 流程：Sense 论文在线 CFM，clean Emilia 在线退化，GT S3 token 条件。
- 初始化：随机冷启动，无预训练 checkpoint。
- 目标：87,500 optimizer updates；warmup 5,000；peak LR `7.5e-5`；`cond_drop_prob=0.2`；BF16。
- 组批：按时长排序，global frame budget `614400`，8 卡每卡目标 `76800` frames，单 batch 最多 128 条、单条最多 30 s。
- W&B：本地 offline，项目 `CFM-SenSE`。

## 数据

数据清单：

`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005/prepared/paper_cfm_full_noise_v2/data.json`

- clean：6 个 Emilia 清单，约 22,819.28 h，DNSMOS OVRL 筛选后的 clean；
- noise：DNS fullband 63,810 条（约 177.1 h）、DEMAND 48 kHz 288 条（约 24 h）、完整 ESC-US 249,997 条（约 347.218 h）、Sound of Traffic loc1–loc6 15,013 条（约 250.217 h），合计约 798.535 h；不做人声内容过滤；
- RIR：DNS RIR 60,248 条（约 16.8 h）；
- ESC-50 未加入本实验。

## 任务登记

| 类型 | VC job | 节点/NPU | 输出 | 状态 |
|---|---|---|---|---|
| 论文帧预算初版 | `job-179220632469359169691-chenguanyu` | `szaic-mlops-npu-0006` / 8 | `runs/sense_paper_emilia_escus_traffic_full_noise_350k_8npu_20261017` | 已按用户要求停止，保留作对照 |
| 614400 帧正式训练（旧 CPU/旧前端进程） | `job-179220804099946645542-chenguanyu` | `szaic-mlops-npu-0006` / 8 | `runs/sense_paper_emilia_escus_traffic_full_noise_614400_87500_8npu_20261017` | 已停止，结果保留 |
| 614400 帧正式训练（NPU 前端重启） | `job-179221409822201290482-chenguanyu` | `szaic-mlops-npu-0006` / 8 | `runs/sense_paper_emilia_escus_traffic_full_noise_614400_87500_8npu_npu_frontend_20261017` | 运行中 |

此前的单卡 smoke 输出已于 2026-10-17 清理；本次重启前的 smoke 日志/JSON 也已清理，不作为训练或质量结果引用。正式 8 卡任务和已停止的帧预算对照输出保留。ESC-US 与 Sound of Traffic 的原始压缩归档已在解压校验完成后删除，解压音频、清单和 `status.json` 保留。

新任务目标为 87,500 updates；`614400×87500 = 153600×350000 = 53.76B` 名义帧。旧任务在 update 约 977 时停止，checkpoint 和日志保留；新任务从 update 0 重新开始。
warmup 按比例调整为 5,000 updates，其他 Sense 论文退化、模型和噪声清单保持不变。新任务使用当前 NPU `PaperFrontend`，其运行时记录为 `cfm_device=npu`、`s3_device=npu`、`dsp_device=npu`。
新任务前 4 步 loss 约 52–54；第 1 步包含编译/预取约 52.3 s，之后约 5.7–7.2 s/step，暂无 OOM、HCCL 或数据错误。

正式任务使用一个 VC task（8 个本地 rank），所有 rank 日志的节点均为 `szaic-mlops-npu-0006`，`cfm_device`、S3 和 DSP 均为对应 NPU。

## 速度和前端改动

`PaperFrontend` 增加了变长 batch BigVGAN Mel：每个样本先独立 reflect padding，再在 batch 内补零，随后一次实数 STFT 和 Mel 矩阵乘法，裁回各自有效帧。BigVGAN 也改用 `return_complex=False` 的实数频谱路径，保持幅度公式等价并绕开 CANN 8.2 的复数视图开销。训练 runner 记录 data、frontend、forward/backward 和 optimizer 分段耗时。

新任务第 1 步包含编译和预取，耗时约 52.3 s；update 2–5 为 5.67–7.21 s，update 7–9 为 5.61–5.99 s。当前稳态每步有效帧约 55–61 万，前端分段约 0.4–1.4 s，CFM forward/backward 约 4.4–6.5 s。CPU 数据增强仍由 worker 预取，前端使用 batch 实数 NPU STFT。后续以新任务的 `metrics.jsonl` 为准更新长期速度统计。
