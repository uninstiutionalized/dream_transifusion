# SenSE CFM：ERT 三指标 clean 子集，87,500 步

用户要求：用新筛选的 Emilia clean，保持噪声数据量和 SenSE 管线，单机 8 NPU 训练 87,500 步。
对照为 [上一轮全噪声 SenSE 训练](SENSE_PAPER_FULL_NOISE_20261017.md)，其最终结果见
[87.5k URGENT 评测](URGENT_SENSE_PAPER_FULL_NOISE_87500_20261023.md)。

## 配置

- 配置文件：[sense_paper_ert_quality_87500_8npu.yaml](../configs/sense_cfm_ascend/sense_paper_ert_quality_87500_8npu.yaml)。
- 入口：归档的 `sense.train.train_cfm_paper`，SenSE Base CFM / DiT，1024 dim、22 层、16 heads，337,993,316 参数。
- CFM 随机初始化，从 update 0 开始，无 CFM 初始化或续训 checkpoint；seed 666。
- 条件：clean 音频的冻结 GT S3-v1 token；训练不使用 Dream 预测 token。
- S3 权重目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/s3tokenizer`。
- 学习率：peak `7.5e-5`，warmup `5000` updates，然后线性衰减；目标 `87500` updates。
- `cond_drop_prob=0.2`，`audio_drop_prob=0.5`，原 clean/noisy 时间遮盖保留。
- `cfg_strength`：纯训练不适用；本次无推理或评测任务。
- 单机 8 NPU，BF16，无梯度累积；global `614400` 有效 Mel 帧，每卡 `76800` 帧、最多 `128` 条。
- 沿用这条 SenSE 管线的 **30 秒上限**和全量时长排序组批、每轮打乱；每条 clean 每轮遍历一次，不做语言再平衡。这条管线不是 Dream-GSR 的 10 秒有放回动态采样器。
- 退化和优化器与对照配置逐项一致。训练前端沿用已验证的 NPU CFM/S3/实数 STFT。
- 每 rank 4 workers、4 CPU threads，限制 OMP/MKL/OpenBLAS；对照的线程数为 2，本次为 4。
- 每 5000 步及最后一步保存，`keep_checkpoints=-1` 保留本次全部 checkpoint。
- 离线 W&B，同时记录 TensorBoard loss、lr 和每步耗时；TensorBoard 为新增的可选日志功能，不改变 loss/优化器。

## 数据

新 clean 来源：[ERT 三指标子集](../docs/EMILIA_ERT_QUALITY_SUBSET_20261029.md)。
所有样本同时满足 ERT 表的 DNSMOS OVRL >3.4、UTMOS >3、NISQA >3，且已匹配本地音频。
完整六语种子集为 **2,740,031 条 / 7,753.975732 h**。
对照的 clean 是 EN/ZH，本次使用用户指定的完整六语种新子集。

新 SenSE packed 清单位于：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/Emilia_ERT/
quality_dnsmos_gt3p4_utmos_gt3_nisqa_gt3_20261029/sense_paper_full_noise_20261029/data.json
```

对应 `preparation.json` 登记条数、时长和各噪声/RIR 描述符及其内容 SHA256。
使用 [prepare_sense_ert_quality.py](../scripts/prepare_sense_ert_quality.py) 转换清单，音频不复制、不重编码。

噪声与 RIR 直接复用对照 `paper_cfm_full_noise_v2/data.json` 的原描述符路径：

| 来源 | 条数 | 时长 / h |
| --- | ---: | ---: |
| DNS fullband | 63,810 | 177.1 |
| DEMAND 48k | 288 | 24.0 |
| ESC-US full | 249,997 | 347.218056 |
| Sound of Traffic | 15,013 | 250.216667 |
| **噪声合计** | **329,108** | **798.534722** |
| DNS RIR（另计） | 60,248 | 约 16.8 |

保留原噪声采样及内容筛选口径，没有改用另一个 701.62 小时的去人声噪声池。

## 运行与检查

- 输出：`runs/sense_paper_ert_quality_full_noise_87500_8npu_20261029/`。
- 源码快照：输出下 `source/`，哈希为 `source_sha256.json`；配置快照为 `config.yaml`。
- 启动脚本：[launch_sense_ert_quality_20261029.sh](../scripts/launch_sense_ert_quality_20261029.sh)，副本为输出下 `launch.sh`。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 队列：`pdgpu-sjtu-ai`；一个 task，8 NPU、80 CPU、480G RAM，由调度器分配节点。
- 挂载：`/aistor/sjtu/hpc_stor01/home/chenguanyu` 在容器内保持同一路径。
- 首次提交：`job-179328700367841857215-chenguanyu`，在 `szaic-mlops-npu-0006` 分配到单 task 8 NPU；训练前安装 TensorBoard 时因系统 site-packages 无写权限退出（Error），未产生训练更新。
- 启动修正：TensorBoard 及缺少依赖安装到本次输出下 `python_deps/`，通过 `PYTHONPATH` 使用，不写容器系统 Python。
- 正式重提 parent job ID：`job-179328709817862416627-chenguanyu`；task 为 `job-179328709817862416627-chenguanyu-master-0`，Completed，节点 `szaic-mlops-npu-0006`，一个 task 内 8 NPU。
- 复用已有训练实现，本次不另提交 smoke。packed 清单全量时长和条数复核通过，53 个 clean/noise/RIR 路径抽查均存在。

启动后检查 `allocation.json`、8 份 `runtime_rank*.json`、`rank_logs/`、`metrics.jsonl` 和 TensorBoard。
八个 rank 的 `world_size=8`、`clean_files=2740031`、`noise_files=329108`、`rir_files=60248` 均已核对。
各 rank 的 `cfm_device`、`s3_device`、`dsp_device` 都是对应的 `npu:<rank>`；所有进程在上述同一个 task。
新索引每轮 35,386 个单 rank batch。首次优化更新 loss `50.701935`、lr `1.5e-8`，
耗时 `51.84 s`（含首批加载/编译），有效帧 `594721`，总样本 `580`。
TensorBoard 已产生事件文件，启动期间未发现训练异常。

启动验收到 update **14**：loss `50.936493`；update 3–14 平均 **6.44 s/step**，
范围 `4.51–7.76 s`。这是启动阶段短窗口速度，长期速度以 `metrics.jsonl` 为准。
八份 rank 日志未发现训练异常；TensorBoard 事件中已确认 `train/loss` 和 `train/lr`。
机器可读验收记录为输出下 `startup_validation.json`，最新作业登记为 `job.json`。

## 最新 checkpoint 推理与评测

训练任务最终于 2026-11-04 完成，`metrics.jsonl` 共 87,500 条，最终 checkpoint 为
`model_87500.pt`。训练长期速度（最后 5,000 updates）平均 **5.56 s/update**；最终 update
loss `0.6027`。训练 job 为 `job-179328709817862416627-chenguanyu`，单 task、8 NPU，
节点 `szaic-mlops-npu-0006`。

使用统一 URGENT 2026 nonblind 1023 条输入完成推理，Dream Stage-2 checkpoint
`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`，
Dream 2 步，CFM Euler 8 NFE，`cfg_strength=0.5`，`cfg_null_mode=token_and_noisy`，seed 0，
最长 10 秒窗口、1 秒重叠。推理 job 为 `job-179378780651374085696-chenguanyu`，8 个
shard 全部在 `szaic-mlops-npu-0006`，1023/1023 成功、0 failed。输出为
`runs/inference_urgent26_nonblind_sense_ert_quality_87500_dream2_cfm8_20261104/`。

统一评测结果如下：

| 训练组 | checkpoint | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | DNSMOS P808 | UTMOS | NISQA MOS | CAcc | WER | CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ERT 三指标 clean 子集 | 87.5k | **3.396** | **4.073** | **3.146** | **3.717** | **2.749** | **3.685** | 0.8032 | 0.3336 | 0.1968 |

质量评测 job 为 `job-179378913473522524490-chenguanyu`（`eval-ascend-cann8.2-v2`，
单 NPU）；ASR job 为 `job-179379018952891265448-chenguanyu`（`ascend-espnet-cann8.2`，
单 task、4 NPU）。质量原始指标位于推理目录 `eval_ascend/_dnsmos.json`、
`_utmos.json`、`_nisqa.json`，ASR 汇总位于 `eval_ascend/urgent2026/urgent2026_metrics.json`。
ASR 镜像未安装 `flash_attn`，OWSM 日志显示使用 ESPnet 默认注意力；这只影响 ASR 评测速度。

相对上一版全噪声 87.5k（DNSMOS 3.375/4.054/3.118/3.685，UTMOS 2.618，NISQA 3.438，
CAcc 0.8102，WER 0.3271，CER 0.1898），本次 SIG/BAK/OVRL/P808 分别 `+0.021/+0.019/+0.028/+0.032`，
UTMOS `+0.131`，NISQA `+0.247`；CAcc `-0.0070`，WER `+0.0065`，CER `+0.0070`。
因此筛选 clean 数据对感知质量有明显帮助，但 ASR 内容指标出现小幅退化。
