# 自训 S3 CFM 60k Clean GT 修复管线全量重测（2026-11-29）

用户授权重新提取全部 1023 条 clean S3 token，以当前修复管线重做自训 20k＋40k CFM 的完整推理、质量和 ASR 评测。旧音频、token 和分数保留。

## 已验证的边界

[10 条核查](S3_CFM60K_GT_GAIN_AUDIT_20261129.md)确认：旧 token 配合原始 noisy 幅度可逐样本复现旧音频；不能把论文 GT 补测的 noisy 幅度问题套用到这组旧自训结果。
从 clean WAV 经过当前完整管线重新提取后，10 条共 3448 个 token 中 100 个改变（2.9002%）。
同一 10 条 UTMOS 1.929952 → 1.948476、NISQA 3.162125 → 3.272078，仍低于对应 Dream 输出。
此次全量实验确定这项变化在完整数据集上的影响，不预设 Clean GT 的感知指标一定更高。

## 数据、模型与参数

- 数据集：URGENT2026 track1 nonblind，1023 对；逐条核对 ID、非同文件和时长。
- noisy：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
- clean：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean/0`。
- CFM checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111/model_60000.pt`；读取 EMA；22 层 × 1024，text_dim=512，S3 4096 类。
- 推理配置：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/gt_s3_cfm_inference_20261115.yaml`。
- 训练配置：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/configs/sense_cfm_ascend/emilia_s3_merged_noise_22x1024_10s_20k40k_8npu.yaml`。记录的两阶段 LR=7.5e-5/1.5e-5、warmup=5000/0、cond_drop_prob=0.2；本次没有训练更新。
- S3：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/s3tokenizer` 中的 speech_tokenizer_v1。
- 声码器：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x`；保留 NPU replicate-padding 的 index_select 修复。
- 不运行 Dream；DLM 栏为“不适用（Clean GT）”。clean token 从 WAV 重新提取，不复用旧缓存。
- clean：mono → 24k 重采样 → 整条 peak normalize → 16k → 对齐分窗 → S3。
- noisy：保留原始幅度；noisy Mel 作为 CFM 条件，不输入 clean Mel。
- CFM：FP32，Euler 8 步，CFG=0.5，null=token_and_noisy，CFM seed=0，sway=-1。
- 最长 10 秒的变长分窗，重叠 1 秒；match_rms=true；无额外输出峰值缩放，24 kHz PCM16。
- 本次推理/纯评分的 LR、warmup、cond_drop_prob 均不适用；纯评分 CFG 不适用，评分输入为上述 CFG=0.5 生成结果。
- 本地 Docker，物理 NPU 7 映射为逻辑 npu:0，batch=1。推理、质量评测和 ASR 在同一空闲卡上依次执行；0–3 流式任务与 4–6 训练继续运行。
- 输出：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_s3_cfm60k_clean_gt_fixed_20261129`。

## 执行与追踪

- 推理入口：[run_s3_cfm60k_clean_gt_2npu.sh](../scripts/run_s3_cfm60k_clean_gt_2npu.sh)，第二参数显式传 1（单卡），复用 [infer_urgent_gt_token_cfm_4npu.py](../scripts/infer_urgent_gt_token_cfm_4npu.py) 的已验证 fresh-token 路径。
- 推理镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 质量镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`。
- ASR 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`。
- 本地命令、容器 ID、状态记录在 `local_pipeline_state.json`，自动运行计划为 `evaluation_plan.json`；最初取消的 VC 提交保留在 `submission.json`。
- checkpoint 以 .pt 原后缀复制到本地容器 /tmp；元数据记录源文件 SHA256。
- 推理自动验证全部 1023 条覆盖、有限值、输出时长、参数和 token 文件后，才启动完整评分。
- 本地控制器：[run_s3_clean_gt_local.py](../scripts/run_s3_clean_gt_local.py)，按计划检查 token_and_noisy；状态在 `local_pipeline_state.json` 和 `evaluation_state.json`。
- 生成参数、计数和最终分数分别写入 `wandb_inference_metrics.json`、`wandb_evaluation_metrics.json`，为可导入 W&B 的结构化记录，未宣称在线同步。

## 评测口径与结果位置

DNSMOS CPU ONNX 8 workers；UTMOS22 strong NPU 逐条；NISQA nisqa.tar NPU batch=8。
ASR 为 OWSM v3.1 EBF，beam=5、官方 language、whisper_basic，CAcc=1−CER；与历史两行使用同一入口脚本。

- `eval_ascend/_dnsmos.json`：SIG、BAK、OVRL、P808。
- `eval_ascend/_utmos.json`、`eval_ascend/_nisqa.json`。
- `eval_ascend/urgent2026/urgent2026_metrics.json`：CAcc、WER、CER。
- 完整性校验后汇总 `metrics_summary.json`、`comparison_summary.json`，并自动在本文追加旧 GT、旧 Dream、本次新 GT 的同集比较表。

本地全量推理、质量和 ASR 评测均已完成，覆盖全部 1023 条。三阶段容器均以 exit code 0 结束；质量 CSV 的 ID 集合、唯一性和有限值及 ASR 条数均已校验。最终同集比较见文末。

## 提交登记

- 用户明确改为本地执行，已取消尚未开始的 VC job `job-179595406442109786235-chenguanyu` 并停止其提交评分控制器；取消日志 `vc_cancel.log`。
- 本地控制器 PID 和命令记录在 `local_controller_process.json`，日志 `local_controller.log`。仅使用空闲物理 NPU7，整个流程不再提交 VC。
- 本地三阶段的实际容器 ID、命令、进度状态写入 `local_pipeline_state.json`；完整结果自动追加本文。
- 本地推理容器：`b5ecd6aef1a1e8a27c444973e0ab13bc8546586eb8b4ddbd6a7e7a08a3272958`；控制器 PID `333517`；物理 NPU7 / 逻辑 npu:0。已输出 `GT_PAIRS_READY 1023`，元数据确认 EMA60k、token_and_noisy、noisy_normalization=none、单卡单分片。
- VC 列表已确认原 job 状态 `Canceled`；原 VC 评分控制器已停止，没有为本次产生任何 VC 评分任务。
- 本地宿主机 `szaic-hpc-debug-0003`；已出现 `GT_PROGRESS 0 1 1023`，确认实际产出。S3、CFM、DiT、BigVGAN 参数均为 npu:0/FP32，CFM 和 BigVGAN 实际输入也通过设备检查。
- 首条 `fileid_1` 与已验证 10 条 fresh-token probe 的音频字节和 token JSON 完全相同；核对结果 `first_file_replay_check.json`，说明本地全量启动沿用了同一生成路径。
- shell、内嵌 Python 及控制器语法检查通过；生成路径沿用已成功的 10 条 fresh-token 验证，无须重复 NPU 探针。

## 最终指标（本地完成，逐项核对 1023 条）

| 条件 | SIG | BAK | OVRL | P808 | UTMOS | NISQA_MOS | CAcc | WER | CER |
|---|---|---|---|---|---|---|---|---|---|
| 旧 Clean GT | 3.318 | 3.878 | 2.983 | 3.642 | 2.204 | 3.356 | 0.9120 | 0.1684 | 0.0880 |
| Dream 两步预测 S3（历史可比 baseline） | 3.363 | 3.984 | 3.074 | 3.691 | 2.359 | 3.698 | 0.8097 | 0.3262 | 0.1903 |
| 修复管线 Clean GT（本次） | 3.321 | 3.881 | 2.986 | 3.641 | 2.202 | 3.356 | 0.9109 | 0.1709 | 0.0891 |

全量结论：重新提取 clean token 后，结果与旧 Clean GT 几乎不变。DNSMOS OVRL +0.003，UTMOS −0.002，NISQA MOS 在三位小数上不变；WER 增加约 0.255 个百分点。10 条诊断样例上的小幅改善未体现在全量均值上。
因此，本次前处理调整不能解释 Clean GT 与 Dream 预测 token 的感知分数差距。Dream 的无参考质量指标仍较高，Clean GT 的 ASR 错误率仍明显较低。不能仅凭此差距断定预处理必有错误；本实验也不单独证明全部管线均无其他问题。

- 本地推理耗时约 80.4 分钟，质量评测约 16.0 分钟，ASR 约 76.6 分钟。
- 完整九项及 NISQA 子项原始结果：输出目录 `metrics_summary.json`；对比和差值：`comparison_summary.json`。
