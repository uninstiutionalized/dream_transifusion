# 临时输出清理记录（2026-11-30）

已删除57个独立目录根；文件条目10,994个；删除前stat分配块合计38,622,412,800 bytes（35.97 GiB）。
此为被删除文件的stat分配块统计；硬链接、共享文件系统计费和快照可能影响实际释放空间，不把它当作磁盘free-space差值。

用户授权清理闲置smoke/debug/benchmark/profiler输出。删除前检查本地进程、VC状态、保存输入依赖、软链接、完整评测和非临时checkpoint；按明确路径操作且不跟随软链接。
保留最初RE-USE CPU/NPU波形、流式正确性profile和正式实验依赖库。正式训练、数据索引、1023条评测、train500、试听页、TensorBoard和正在运行的流式任务保留。

| 原目录 | 结果 | 原分配量/GiB | 普通文件条目数 | 原因 | 小型摘要 |
| --- | --- | --- | --- | --- | --- |
| runs/_debug_ctc_latent_cfm_2npu | deleted | 3.7204 | 17 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/272ed3a16270.json>) |
| runs/_debug_ctc_validation_8npu_20261124 | deleted | 3.7206 | 35 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/6415474b4e89.json>) |
| runs/_debug_native_latent_cfm_only_local4 | deleted | 0.0001 | 13 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/edf152ea729c.json>) |
| runs/_debug_native_latent_cfm_only_local4_small | deleted | 0.0001 | 15 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/68838164b468.json>) |
| runs/_debug_native_latent_cfm_only_local4_v2 | deleted | 0.0002 | 21 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/bc6f6ec4f53a.json>) |
| runs/_debug_native_latent_joint_local4_small | deleted | 0.0001 | 21 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/c8bd2122874c.json>) |
| runs/_smoke_random_longcat_input_20261119 | deleted | 0.0000 | 0 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/e4acbb4f214c.json>) |
| runs/_smoke_random_longcat_output_20261119 | deleted | 0.0008 | 20 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/b713b8a317fe.json>) |
| runs/cfm_emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu_20261119_smoke2 | deleted | 5.0750 | 225 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/66346e7e21c3.json>) |
| runs/cfm_emilia_longcat_rate_matched_22x1024_10s_20k40k_4npu_20261119_startup_fail | deleted | 0.0053 | 197 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/ce61d45722fe.json>) |
| runs/debug_dlm_latent_frameequiv_19200_20261020 | retained_permission_denied | 0.0000 | 2 | 目录属于guxiaoyu，ACL不授予当前用户写权限；在自有容器中以root重试仍被共享存储拒绝。保留目录，不更改他人ACL。 | [摘要](<cleanup_summaries/6f1e00bce110.json>) |
| runs/local_bucket_dynamic_1npu_20261117 | deleted | 0.0001 | 12 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/75b2e2da819c.json>) |
| runs/local_bucket_dynamic_1npu_20261117_long | deleted | 0.0002 | 12 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/4b9feec6f4e4.json>) |
| runs/local_bucket_dynamic_1npu_20261118_fair | deleted | 0.0001 | 12 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/9fd85f924380.json>) |
| runs/local_bucket_dynamic_4npu_20261117 | deleted | 0.0000 | 2 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/9f4915dd2504.json>) |
| runs/local_bucket_dynamic_4npu_20261117_b | deleted | 0.0000 | 2 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/a365c2e5ed0a.json>) |
| runs/local_bucket_fixed_1npu_20261117 | deleted | 0.0001 | 12 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/7f613217394e.json>) |
| runs/local_bucket_fixed_1npu_20261117_coarse | deleted | 0.0001 | 9 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/eba5f05065f0.json>) |
| runs/local_bucket_fixed_1npu_20261117_coarse2 | deleted | 0.0001 | 12 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/071f0a91445d.json>) |
| runs/local_bucket_fixed_1npu_20261117_coarse3 | deleted | 0.0001 | 12 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/a95af5d04439.json>) |
| runs/local_bucket_fixed_1npu_20261117_correct | deleted | 0.0001 | 12 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/227b9f17a5ee.json>) |
| runs/local_bucket_fixed_1npu_20261117_fullshape | deleted | 0.0001 | 12 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/4c52cb14bc05.json>) |
| runs/local_bucket_fixed_1npu_20261117_long | deleted | 0.0002 | 12 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/32f6082c1f5c.json>) |
| runs/native162m_exact_smoke | deleted | 0.0001 | 17 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/0cf05bf5e63c.json>) |
| runs/native162m_exact_smoke2 | deleted | 0.0001 | 17 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/8c89d02f17ad.json>) |
| runs/native162m_exact_smoke4 | deleted | 7.4226 | 70 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/f3031d7dec84.json>) |
| runs/native162m_joint_smoke | deleted | 0.0001 | 17 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/505376af79e9.json>) |
| runs/native162m_joint_smoke2 | deleted | 0.0003 | 33 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/b7278f114ec3.json>) |
| runs/native_audio_dlm_cfm_pipeline_profiler_20261116 | deleted | 2.0674 | 969 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/4839f504fbf0.json>) |
| runs/native_audio_dlm_cfm_pipeline_profiler_bucket_20261117 | deleted | 1.8957 | 944 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/31e3fc6dc565.json>) |
| runs/native_audio_dlm_cfm_pipeline_profiler_fastmask_20261117 | deleted | 0.6370 | 848 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/6a88ccc282c0.json>) |
| runs/native_audio_dlm_cfm_pipeline_profiler_indexselect_20261117 | deleted | 1.9060 | 947 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/24c1267868d5.json>) |
| runs/native_audio_dlm_cfm_pipeline_profiler_novarlen_20261116 | deleted | 1.9632 | 942 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/c1c22d39e1b6.json>) |
| runs/native_audio_dlm_cfm_pipeline_profiler_rope_20261117 | deleted | 1.9113 | 948 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/4f23bc930c38.json>) |
| runs/native_audio_dlm_cfm_pipeline_profiler_swiglu_20261116 | deleted | 1.9811 | 940 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/8bc4632e984c.json>) |
| runs/native_audio_dlm_cfm_pipeline_profiler_trueoverlap_20261117 | deleted | 1.9680 | 940 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/6e26ff7838ac.json>) |
| runs/native_formal_cpu_frontend_bench6_20261117 | deleted | 0.0002 | 27 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/03b3ebc597fa.json>) |
| runs/native_formal_fastmask6_20261117 | deleted | 0.0002 | 27 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/98cbb41b2539.json>) |
| runs/native_formal_oldmask6_20261117 | deleted | 0.0002 | 27 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/98c04fce2e80.json>) |
| runs/native_pipe_audit_nosync_trace6_20261117 | deleted | 0.4146 | 624 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/4f8edf4173c2.json>) |
| runs/native_pipe_audit_qkv_trace6_20261117 | deleted | 0.4207 | 624 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/67e559f6bb11.json>) |
| runs/native_pipe_mask_candidate_trace6_20261117 | deleted | 0.4244 | 628 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/3fb95acdff1d.json>) |
| runs/native_pipe_nofind_trace6_20261117 | deleted | 0.4152 | 648 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/647b4deb9cb3.json>) |
| gse_baseline/runs/reuse_batch_b4_10_20261126 | deleted | 0.0000 | 0 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/dd55b31174cf.json>) |
| gse_baseline/runs/reuse_batch_b4_10_20261126e | deleted | 0.0014 | 10 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/3c605079b409.json>) |
| gse_baseline/runs/reuse_bench | deleted | 0.0000 | 0 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/191fe2430d84.json>) |
| gse_baseline/runs/reuse_bench10_8k_20261126 | deleted | 0.0040 | 10 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/bad08f20eb8f.json>) |
| gse_baseline/runs/reuse_bench10_8k_20261126d | deleted | 0.0040 | 10 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/2c3f0a28f917.json>) |
| gse_baseline/runs/reuse_bench8k | deleted | 0.0000 | 2 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/517907215239.json>) |
| gse_baseline/runs/reuse_smoke_8k_20261126b | deleted | 0.0003 | 1 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/358db11390ec.json>) |
| gse_baseline/runs/reuse_smoke_8k_20261126c | deleted | 0.0009 | 2 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/a95b1219339a.json>) |
| gse_baseline/runs/smoke | retain | 0.0012 | 14 | 保留最初 CPU/NPU parity 波形和实时 RE-USE 正确性证据；文档 GSE_BASELINE_SOURCES_20261126.md 引用 | — |
| gse_baseline/runs/urgent_smoke | deleted | 0.0006 | 1 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/e4f358b362d8.json>) |
| gse_baseline/runs/urgent_smoke2 | deleted | 0.0015 | 13 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/2bb433f657b2.json>) |
| gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu0123_20261129_init_failed | deleted | 0.0000 | 8 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/a416aa8f2f09.json>) |
| gse_baseline/runs/gse_baseline_urgent/gap_urgenet_urgent2026/npu_smoke10 | deleted | 0.0040 | 10 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/b52475ca3c36.json>) |
| gse_baseline/runs/gse_baseline_urgent/metis_se_urgent2026/smoke_npu0 | deleted | 0.0000 | 1 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/6057346f7355.json>) |
| gse_baseline/runs/gse_baseline_urgent/metis_se_urgent2026/smoke_npu0_v2 | deleted | 0.0000 | 1 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/caa48bbc8add.json>) |
| gse_baseline/runs/gse_baseline_urgent/metis_se_urgent2026/smoke_npu0_v3 | deleted | 0.0003 | 3 | 人工复核为闲置 smoke/debug/benchmark/profiler 或失败启动输出；配置引用仅是输出地址，非保留任务的输入；删除前归档小型配置、统计和日志尾部 | [摘要](<cleanup_summaries/991e426427f5.json>) |
| runs/sense_paper_ert_quality_full_noise_87500_8npu_20261029/python_deps/werkzeug/debug | retain | 0.0001 | 10 | 正式实验的 Python 依赖库代码，werkzeug/debug 不是调试输出；不清理 | — |
| gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu0123_20261129/realtime_reuse/profile_packets/6fe9680821f1_12996_20261129070802833_ascend_pt/ASCEND_PROFILER_OUTPUT | retain | 0.0000 | 1 | protected formal run or correctness evidence: /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu0123_20261129 | — |
| gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu0123_20261129/realtime_reuse/profile_packets_v2/6fe9680821f1_14564_20261129070922837_ascend_pt/ASCEND_PROFILER_OUTPUT | retain | 0.1442 | 4 | protected formal run or correctness evidence: /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu0123_20261129 | — |

原始审计：[cleanup_plan.json](cleanup_plan.json)；执行结果：[cleanup_result.json](cleanup_result.json)。
另按用户后续指令删除Dream Transfusion的25个YAML和1个专用启动脚本；这些不计入上述结果目录数量。详见 [删除登记](retired_dream_transfusion.json)。
