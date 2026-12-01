# Native Audio DLM 150k + teacher-forced S3 CFM 60k

## 系统和检查点

这是两个独立训练模型的离散 S3 级联，不是连续 latent 联合 CFM。

- Native：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/train_s3_sense_16k_whisper_layerweighted_native162m_stage2/checkpoint_step_00150000.pt`。
  已读取 checkpoint，确认 step=150000；19 层、hidden=768、输出 4096 S3 类别。
- CFM：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111/model_60000.pt`，使用 EMA。
  22×1024、text_dim=512，训练时 clean S3 teacher forcing；训练配置为同目录 `resolved_config.yaml`。
- 声码器：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/bigvgan_v2_24khz_100band_256x`，仓库的 NPU index_select replicate-padding 修复。

## 数据、参数、输出

- URGENT 2026 nonblind noisy，1023 条：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
- 输出：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_native150k_s3_cfm60k_20261124`。
- Native 2 步，temperature=0、legacy 解码；CFM Euler 8 步、sway=-1、CFG=0.5（命令行显式指定）、seed=0。
- 最大 10s、重叠 1s；较短音频按原长推理；batch=1/卡；2 卡分片（按用户最新要求由 4 卡改为 2 卡）。仅 noisy 音频输入，保存逐窗口预测 token。
- CFG 无条件分支同时丢弃 token 和 noisy Mel，与 CFM 训练一致。
- 推理无学习率、warmup、随机条件丢弃。CFM 训练 LR=7.5e-5/1.5e-5、warmup=5000/0、cond_drop_prob=0.2。
  Native 原训练 LR=2e-4/5e-5，stage2 warmup=0、condition_dropout=0.05；不续训。
- 正式任务 `--num-task 1 --gpu-per-task 2`，无固定节点；两个大 checkpoint 先复制到节点本地再启动 worker。
- 推理镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 参数与 job ID：[plan.json](URGENT_NATIVE150K_S3_CFM60K_20261124_plan.json)。脚本：`scripts/run_native_s3_cfm_urgent.py`。
- W&B：`dream-gsr`，offline；推理 run 位于输出目录的 `wandb/`。评测保留可导入 W&B 的 `wandb_evaluation_metrics.json`。

## 评测与状态

- 原 2 卡 VC job `job-179549519612098310116-chenguanyu` 已取消，改为本机 Docker 两卡运行：`local-docker-native150k-s3cfm60k-2npu-20261124`。
- 本机推理已完成：1023/1023 条、0 失败；两个本地 rank 分别处理 512/511 条。生成音频在输出目录根部，逐窗口 Native token 在 `shard0/`、`shard1/` 的 `*.tokens.json`。
- 与同样 10 秒切窗的 clean S3 token 参考逐位置比较，Native S3 token accuracy=`0.3118051692`，记录见 `token_accuracy_aligned.json`。
- 质量评测 VC job `job-179550315206892445532-chenguanyu` 已按用户本地评测要求取消；旧自动提交控制器已停止。
- 本地评测已完成：质量容器使用物理 NPU 6，ASR 容器使用物理 NPU 7，各 1 卡；质量和 ASR 均覆盖 1023 条。ASR 转写完成后汇总脚本曾因旧 shell wrapper 的拼写残留退出，已直接复用 1023 条转写缓存重算，未重复推理。
- 本地控制器 `scripts/run_local_urgent_eval.py`，PID 1456506；完整命令、parent 推理 ID 和状态保存于 `evaluation_state.json`，日志为 `local_evaluation_controller.log`、`local_quality.log`、`local_asr.log`。
- 旧 4 卡 job：`job-179549500251738469564-chenguanyu`，用户要求改为 2 卡，已在 Pending 时取消，未产生全量推理输出。
  短任务队列提交被拒绝（当前账号无权限），未产生对应 job。
- 提交命令和响应：输出目录 `submission.json`；控制器日志：`evaluation_controller.log`。

本地首轮验证定位到 Native FP32 推理的 `[B,1,1,T]` mask 不被 CANN 支持；
已改成等价 `[B,1,T,T]` mask，保持 FP32 精度和 key-padding 语义。
BF16 的 TND 路径不变。长度 694（无 padding）、1004（尾部 13 个 padding）
两组 CPU/NPU attention 输出最大误差分别 `1.164e-7` / `1.080e-7`，均有限。
原始记录：输出目录 `attention_cpu_npu.json`；完整链路验证：`validation_fixed/`。
修复后两条验证均成功（含一条超 10s 的两窗口音频），0 失败；首次编译 53.5s，第二条两窗口 6.0s。

状态以输出目录 `inference_meta.json`、`evaluation_state.json` 为准。本地评测不提交 VC。
质量镜像为 `eval-ascend-cann8.2-v2`，ASR 镜像为 `ascend-espnet-cann8.2`。
DNSMOS 使用 CPU ONNX，UTMOS 每卡逐条，NISQA batch=8；ASR 每卡逐条，单分片。

指标口径沿用既有比较：DNSMOS SIG/BAK/OVRL/P808、UTMOS、NISQA、OWSM beam=5 的 CAcc/WER/CER。
纯评测 LR、warmup、cond_drop_prob、CFG 均不适用。文件位于输出目录的
`eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json`、`urgent2026/urgent2026_metrics.json`；
完整性验证后汇总到 `metrics_summary.json`。本次最终指标：DNSMOS SIG/BAK/OVRL/P808=`3.291/3.917/2.985/3.631`，UTMOS=`2.237`，NISQA MOS=`3.266`，CAcc/WER/CER=`0.7995/0.3419/0.2005`；Native S3 token accuracy=`0.311805`。
