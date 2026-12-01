# Dream-7B Transfusion 90k URGENT 评测（2026-10-30）

Dream-7B DLM latent 条件 + Transfusion 声学分支；两阶段累计 90,000 updates。

2026-11-06 定性补充：这里评测的是**冻结语义、仅训练声学的初始化基线**，没有
S3/DLM 优化和 flow 到 Dream 的梯度回传。后续联合训练另见
[90k 起点 + 新增 20k/40k](TRANSFUSION_JOINT_FROM90K_20K40K_20261106.md)。

- Checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/transfusion_dream7b_30k60k_10s_npu/stage2/model_90000.pt`
- 训练记录：[30k + 60k](TRANSFUSION_DREAM7B_30K60K_10S_NPU_20261019.md)。
- 第二阶段训练配置：semantic/acoustic LR `1e-5/2e-5`，warmup `0/0`，`cond_drop_prob=0.2`；语义分支冻结。
- 本次推理和纯评测不启用学习率、warmup 或随机条件丢弃。
- 推理：Dream 2 步、FM 8 步、temperature 0、CFG 0.5（CLI 显式覆盖，与 checkpoint 相同）；10 秒窗口、1 秒重叠。
- 单 task 4 NPU，各卡 batch=1，逻辑设备 0–3；不指定节点；checkpoint 先复制到节点本地。
- 启用 NPU fused attention、varlen、native GQA、fused RoPE；设备审计见各 shard/summary.json。
- seed=0；文件按字典序 round-robin 分四片，每片使用 seed+片内序号，chunk 再加序号。
- 输入（1023 条）：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`
- 输出：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_nonblind_transfusion_dream7b_90k_dlm2_fm8_20261030`

## 作业与状态

控制器状态：`complete`。

- 推理：`job-179329121622878220394-chenguanyu`；镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`；4 NPU；状态 `Completed`。
- quality：`job-179329258137225396293-chenguanyu`；1 NPU；状态 `Completed`；镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`；parent `job-179329121622878220394-chenguanyu`。
- asr：`job-179329261970616975418-chenguanyu`；4 NPU；状态 `Completed`（2026-11-02 查询调度器确认）；镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`；parent `job-179329121622878220394-chenguanyu`。

## 指标口径

DNSMOS CPU ONNX（8 workers）；UTMOS22 strong 在 NPU 逐条计算；NISQA nisqa.tar 在 NPU、batch=8。ASR 使用 OWSM v3.1 EBF，4 卡各自逐条解码，beam=5、oracle language、whisper_basic，CAcc=1−CER。纯指标评测的 CFG 不适用，使用上述 CFG 0.5 推理输出。

质量作业出现 `[DNSMOS]` 后才提交 ASR。控制器不占 NPU；状态、命令、task 日志保存于输出目录。

原始指标：`eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json`、`eval_ascend/urgent2026/urgent2026_metrics.json`；每项检查 1023 条后汇总到 `metrics_summary.json`。

| 训练组 | checkpoint | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | DNSMOS P808 | UTMOS | NISQA MOS | CAcc | WER | CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SenSE 新数据全噪声 | 87.5k | 3.375 | 4.054 | 3.118 | 3.685 | 2.618 | 3.438 | 0.8102 | 0.3271 | 0.1898 |
| Dream-7B Transfusion | 90k | 3.200 | 3.563 | 2.805 | 3.398 | 1.829 | 2.990 | 0.6110 | 0.5610 | 0.3890 |
