# URGENT 四组 60k CFM 评测

输入均为 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`，1023 条。官方 clean 位于同一 Track1 下 `nonblind_with_label/simulation_non_blind/clean/0`。

任务、完整命令、镜像、输出目录见 [jobs.json](URGENT_FOUR_WAY_EVAL_20261115_jobs.json)。质量使用 eval-ascend-cann8.2-v2，每组单任务 1 NPU；ASR 使用 ascend-espnet-cann8.2，每组单任务 4 NPU，官方 OWSM beam 5。结果写入各目录 `eval_ascend/`，ASR 汇总为 `eval_ascend/urgent2026/urgent2026_metrics.json`。

CFM checkpoint：S3 为 `runs/cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111/model_60000.pt`；LongCat 为 `runs/cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111/model_60000.pt`，训练配置为同目录 `resolved_config.yaml`。Dream LoRA 分别为 `runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt` 和 `runs/train_longcat_semantic_dlm_stage1_8npu_dataequiv_20261110/checkpoint_step_00037500.pt`。

四组输出由 jobs.json 的 `output` 字段定位。所有组 CFM 8 步，CFG 0.5、token_and_noisy、seed 0；Dream 两组为 2 步、temperature 0、10 秒窗口、1 秒重叠。GT 两组当前实现整条 clean token + noisy Mel 解码，**没有实施相同的 10 秒切窗**，长音频不能直接归因为只替换 token 的严格消融。

## Token accuracy 有效范围

原 `token_accuracy.json` 对 422 条长音频错误地把最后一个窗口预测与整条 clean token 比较，不能引用其全量均值。601 条长度完全匹配子集的 token 加权准确率：S3 0.34060708486595753，LongCat 0.3546215564994908。修正范围的结果保存为各 Dream 输出目录 `token_accuracy_length_matched_only.json`；这仍不是 1023 条全量 ACC。后续须完整保存逐窗口预测及时间位置，以相同窗口提取 clean GT 后重算。

当前四组音频完整（各 1023 条），质量及 ASR 评测已提交，最终分数以生成的指标文件为准。
