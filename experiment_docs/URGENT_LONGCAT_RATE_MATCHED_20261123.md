# URGENT LongCat rate-matched CFM 60k 评测

> 2026-12-01：用户取消本实验，checkpoint和两组推理输出已删除。下文指标仅保留为历史记录，路径已退役。见[退役记录](JOINT_CFM_RENAME_LONGCAT_RETIRE_20261201.md)。

## 任务

评测 LongCat semantic rate-matched CFM（Stage 1 20,000 + Stage 2 40,000，累计
60,000 updates）在 URGENT 2026 Track-1 nonblind 测试集上的表现，并与同期
LongCat `prefix_pad` CFM 及 S3 CFM 使用相同推理协议对比。

- 输入：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`
- clean GT：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean/0`
- 输入数量：1023 条
- CFM checkpoint：`runs/cfm_emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu_20261119/model_60000.pt`
- CFM 配置：`configs/sense_cfm_ascend/emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu.yaml`
- LongCat semantic checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec/ckpts/LongCatAudioCodec_encoder.pt`
- Dream checkpoint：`runs/train_longcat_semantic_dlm_stage1_8npu_dataequiv_20261110/checkpoint_step_00037500.pt`

训练配置记录：Stage 1/2 LR `7.5e-5 / 1.5e-5`，warmup `5000 / 0`，
`cond_drop_prob=0.2`；训练使用官方 LongCat normalized waveform × `32767.0`。

推理统一使用 Dream semantic 2 步、CFM Euler 8 步、`cfg_strength=0.5`、
`cfg_null_mode=token_and_noisy`、seed 0、最长 10 秒、1 秒重叠。Dream 路径使用
预测 LongCat token；GT 路径使用对应 clean LongCat token，只用于 oracle 对照。

## 已提交任务

| 路径 | 任务 | VC job | 状态 |
|---|---|---|---|
| `runs/inference_urgent26_nonblind_cfm_longcat_rate_matched_22layer_10s_60k_20261123` | Dream 预测 token + rate-matched CFM | `job-179540644964288036882-chenguanyu` | Completed，1023/1023 |
| `runs/inference_urgent26_nonblind_gt_longcat_rate_matched_22layer_10s_60k_20261123/shard0` | clean GT token + rate-matched CFM | `job-179540645220589832599-chenguanyu` | Completed，1023/1023 |

两项均使用 Ascend CFM 镜像，单 VC task、单机单 NPU。原计划的 4-NPU 任务因当前
可用资源不足已取消，改为立即运行的单 NPU 任务；推理逻辑和输出协议不变。
GT 推理使用输出目录中的 `cfm_inference.yaml`，其 `text_alignment` 保留为
`rate_matched`，未复用旧 `prefix_pad` 配置。

质量评测使用本机 Docker `eval-ascend-cann8.2-v2`，ASR/CAcc 使用本机 Docker
`ascend-espnet-cann8.2`。质量指标均为 1023 条完整结果；ASR 使用 OWSM v3.1 EBF、
beam 5、三张独立 NPU 容器（一容器一物理卡），避免多进程映射到同一 NPU。
原始结果位于各输出目录的 `eval_ascend/`（GT 在 `shard0/eval_ascend/`）。

## 结果

| 语义条件 | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | P808 | UTMOS | NISQA MOS | CAcc | WER | CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dream 预测 LongCat | 3.193 | 3.875 | 2.883 | 3.534 | 1.922 | 3.061 | 0.7358 | 0.4270 | 0.2642 |
| clean GT LongCat（oracle） | 3.186 | 3.851 | 2.867 | 3.530 | 1.912 | 3.050 | 0.7594 | 0.3952 | 0.2406 |

W&B 离线记录分别位于 Dream 输出目录和 GT `shard0` 输出目录的 `wandb/`。
