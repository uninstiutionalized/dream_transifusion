# URGENT200 每10k生成验证与历史补测

2026-12-01后续变更：LongCat rate-matched已按用户要求退役，6个请求已取消；当前保留5组、36个checkpoint。下文42个是最初提交范围。代码入口已改为`enhance_joint_cfm`。见[变更记录](JOINT_CFM_RENAME_LONGCAT_RETIRE_20261201.md)。

2026-12-02完成核验：保留的36/36个checkpoint全部完成，0个排队、0个运行、0个失败；最后一个任务于12月2日01:19:40（UTC+8）完成。逐个重新读取并校验200条音频计数、DNSMOS/NISQA逐条记录、ASR转写及汇总，共7200条输出，汇总与已发布指标一致。S3、LongCat clean、Native、CTC各覆盖10k～60k的6个点，noisy LongCat覆盖10k～120k的12个点；TensorBoard 6007 API确认五组CAcc曲线的全部步数点已可读取。当前完整指标见各`validation_urgent200/update_XXXXXXXX/metrics_summary.json`及`runs/urgent200_validation/status_latest.json`。

用户已授权所有现有训练pipe接入，并补测近期S3、LongCat、Native、CTC的历史checkpoint。实现及操作说明：[URGENT200_VALIDATION.md](../docs/URGENT200_VALIDATION.md)。

## 固定设置

- 数据：`configs/evaluation/urgent200_manifest.json`，URGENT2026 nonblind固定200条，1546.24735秒，118条≤10秒、82条>10秒；seed20261201，语言/时长分层抽样。noisy来自`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`，配对clean和官方文本均记录在manifest。
- 推理：每卡batch1，CFM8步、CFG0.5、10秒窗口/1秒重叠、seed0，Native/Dream存在时语义2步。独立clean CFM用oracle clean token，noisy LongCat用noisy token，连续模型用实际推理latent。协议与权重类型分别保存，不把不同条件混称为同一系统。
- 评测无学习率、warmup或随机cond_drop；目标不是optimizer更新。历史训练设置保存在每个`request.json/training_config`，CFM通常stage1 LR7.5e-5/warmup5000、stage2 LR1.5e-5/warmup0；Native/CTC stage1 LR1e-4/warmup5000、stage2 LR1.5e-5/warmup0。上述训练cond_drop=0.2，实际LR另随调度衰减。
- 本机`szaic-hpc-debug-0003`，仅本地NPU4/5/6，无VC提交。三类Docker镜像使用项目规定的CFM、eval-v2、ESPnet镜像，见公共JSON。
- 指标：DNSMOS SIG/BAK/OVRL/P808，NISQA MOS及子项，CAcc/WER/CER。质量CSV和OWSM转写必须覆盖全部200个唯一ID才记complete。

## 补测范围

下表根目录都位于项目`runs/`。10k为累计update间隔，4卡模型不自动改成20k间隔。

| 实验目录 | checkpoint | 数量 |
|---|---|---:|
| `cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111` | model_10000…60000 | 6 |
| `cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111` | model_10000…60000 | 6 |
| `cfm_emilia_longcat_noisy_official_22x1024_10s_40k80k_4npu_20261112` | model_10000…120000 | 12 |
| `cfm_emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu_20261119` | model_10000…60000 | 6 |
| `native_latent_cfm_joint_20k40k` | stage1/model_10000,20000；stage2/model_30000…60000 | 6 |
| `ctc_latent_cfm_20k40k_canonical_20261125` | stage1/model_10000,20000；stage2/model_30000…60000 | 6 |

共42个checkpoint，合计8400条模型输出。Native历史8×38400、rate-matched4×76800的训练量仍少于canonical，不能按相同步数声称等训练量。

输出为各checkpoint同目录的`validation_urgent200/update_XXXXXXXX/`，含request、state、audio、metrics、每阶段命令及日志、metrics_summary和结构化W&B记录。公共队列在`runs/urgent200_validation/queue/`；跨阶段统一TensorBoard在`runs/urgent200_validation/tensorboard/`，另写回原训练`tensorboard/`。

## 验证与运行状态

- 自动化检查：17项通过，覆盖固定抽样、10k触发、请求幂等、指标完整性、Docker成功标记、语义解码器配置及既有CFM验证/采样测试。在CFM镜像中运行，关闭无关pytest插件和无设备测试的torch后端自动加载。
- 实际链路小样本：分别在NPU4/5/6加载S3、LongCat official、CTC canonical的60k checkpoint，选择固定manifest前三条，输出`runs/urgent200_validation/diagnostic_{4,5,6}`。这些只用于验证基础设施，不计入200条正式曲线。
- 三个诊断均走完推理、DNSMOS、NISQA、OWSM ASR和指标发布。各自的`metrics_summary.json`、诊断TensorBoard和W&B导入记录位于诊断目录。
- 正式补测共42个请求，2026-12-01在本地4、5、6号卡启动常驻消费者，宿主机PID分别为1321075、1321079、1321080。首批为S3、CTC、Native各10k。启动参数、镜像和日志位置见`runs/urgent200_validation/workers.json`。实时状态以各`state.json`和`python scripts/urgent200_status.py`为准。
- 当前6006/6007 TensorBoard的展示目录通过`URGENT200`链接读取统一验证曲线。已有训练loss曲线仍可一起查看。按[端口转发说明](../docs/TENSORBOARD.md)访问，横轴选Step。

2026-12-01 16:34（北京时间）核验：42个正式请求中3个运行、39个排队、0个失败，尚无完成全部指标的正式checkpoint。首批S3、CTC、Native的10k均已生成200/200条；S3和CTC的DNSMOS/NISQA已完成并进入ASR，Native正在质量评分。S3的ASR已完成40/200条。正式TensorBoard验证点在完整200条评分并通过一致性校验后发布，不把这些中间进度当成完整结果。三个消费者均仍存活且会自动继续后续请求；最新机器可读快照为`runs/urgent200_validation/status_latest.json`，可运行状态脚本刷新。

2026-12-01 17:41（北京时间）核验：已完成6/42个checkpoint，运行3个、排队33个、失败0个。六组10k均已完成200条生成、质量评分和ASR；TensorBoard 6007的API已能读到六组`valid_urgent200/*`指标。当前本地4/5/6号卡分别推理S3、Native、CTC的20k。已完成任务耗时40.4～46.1分钟/个，三个消费者均存活；按当前速度，剩余补测预计还需约8～9小时，实际取决于后续checkpoint推理与ASR耗时。

此次没有重训、修改训练目标或修复Native已知生成条件差异。保留原结果，新增的固定200条验证专用于观察checkpoint间趋势。
