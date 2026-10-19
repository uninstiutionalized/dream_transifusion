# URGENT CFM checkpoint comparison (2026-10-12)

2026-10-14 补充：SenSE 70k 已完成评测，另完成 guxiaoyu Emilia-only CFM 70k
与 Transfusion 30k 推理，见 [本轮新 checkpoint 对照](URGENT_70K_TRANSFUSION_30K_20261014.md)。
以下状态描述保留 10 月 12 日记录时点。

本轮只比较 CFM。四个 CFM checkpoint 都接论文主线使用的 Dream Stage 2
checkpoint `runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`，输入为 URGENT 2026 Track-1 nonblind 的 1023 条
`fileid_*.flac`：

`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`

Dream masked decoding 为 2 步；CFM 为 Euler、8 NFE、`cfg_strength=0.5`、
`cfg_null_mode=token_and_noisy`、seed 0。推理使用一个 VC task 内的 4 个本地
NPU shard，作业为 `job-179179106417580796724-chenguanyu`，节点为
`szaic-mlops-npu-0003`。四个输出目录均有 1023/1023 个 WAV，0 failed：

| 实验 | CFM checkpoint | 当前状态 | 推理输出 |
| --- | --- | --- | --- |
| Emilia + MLS | `runs/cfm_emilia_mls_lang721_30k60k_8npu_20261008/model_50000.pt` | 50k | `runs/inference_urgent26_nonblind_cfm_eval/emilia_mls_50k/` |
| Emilia + MLS | `runs/cfm_emilia_mls_lang721_30k60k_8npu_20261008/model_70000.pt` | 70k | `runs/inference_urgent26_nonblind_cfm_eval/emilia_mls_70k/` |
| Emilia + MLS | `runs/cfm_emilia_mls_lang721_30k60k_8npu_20261008/model_75000.pt` | 已测；提交首轮评测时的最新 checkpoint | `runs/inference_urgent26_nonblind_cfm_eval/emilia_mls_75000/` |
| Emilia + MLS | `runs/cfm_emilia_mls_lang721_30k60k_8npu_20261008/model_77500.pt` | 当前最新已保存（训练目标 90k） | `runs/inference_urgent26_nonblind_cfm_eval/emilia_mls_77500/` |
| SenSE 原配方 | `../SenSE/runs/cfm_emilia_4x_8npu_20261008/resume_10000_keepall_20261009/model_50000.pt` | 50k；训练当前约 52,272，70k 尚未保存 | `runs/inference_urgent26_nonblind_cfm_eval/sense_50k/` |

质量评测使用 VC 作业 `job-179179801458660698831-chenguanyu`（首轮四个目录）和
`job-179180284149827870971-chenguanyu`（后补 77.5k；均为单 task、4 NPU，
`eval-ascend-cann8.2-v2`）。DNSMOS 使用 CPU ONNX
Execution Provider：当前镜像的 CANN EP 在递归重复输入时会触发释放崩溃，因此
评测脚本为每个目录建立只含根目录 1023 条 WAV 的临时视图。UTMOS 和 NISQA
使用 NPU。完整原始结果在各目录的 `eval_ascend/`，汇总文件为
`runs/inference_urgent26_nonblind_cfm_eval/quality_summary.json`。

| CFM | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | DNSMOS P808 | UTMOS | NISQA MOS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Emilia + MLS 50k | 3.349 | 3.979 | 3.060 | 3.674 | 2.292 | 3.611 |
| Emilia + MLS 70k | 3.377 | 3.995 | 3.093 | 3.695 | 2.394 | 3.664 |
| Emilia + MLS 75k | 3.378 | 3.995 | 3.094 | 3.699 | 2.406 | 3.669 |
| Emilia + MLS 77.5k | 3.380 | 3.997 | 3.096 | 3.699 | 2.413 | 3.670 |
| SenSE 50k | 3.364 | 4.059 | 3.111 | 3.681 | 2.627 | 3.480 |

Emilia + MLS 从 50k 到 70k/75k/77.5k 的三项主观质量代理指标均有小幅提升；
75k 到 77.5k 基本持平。SenSE 50k 的 DNSMOS OVRL 与 BAK 更高、UTMOS 更高，
但 NISQA MOS 较低；这组数字使用相同 Dream 和相同 CFM 推理参数，适合直接观察
CFM checkpoint 差异。RawNet3/WavLM 说话人相似度和 URGENT ASR/CAcc 尚未在本轮
历史记录中补齐。后续评测统一通过 `scripts/run_cfm_quality_4npu.sh` 补跑完整
指标；该入口默认执行 OWSM WER/CER/CAcc，结果写入每个输出目录的
`eval_ascend/urgent2026/urgent2026_metrics.json`。OWSM 使用
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`，并按四个
本地 NPU 分片运行。仅质量诊断才显式设置 `RUN_URGENT_ASR=0`。

SenSE 的 `model_70000.pt` 和最终 `model_87500.pt` 尚未出现；训练保存后应复用
`scripts/run_urgent_cfm_eval_4npu.sh`，只补对应目录和质量评测即可。
