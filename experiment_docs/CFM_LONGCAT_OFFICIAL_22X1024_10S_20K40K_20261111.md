# LongCat CFM：官方幅度约定、22 层、10s、20k＋40k

替代已作废的 20261104 LongCat CFM，严格使用官方 **normalized waveform ×32767.0**
送入底层 `WavToLabel`。只缩放语义 tokenizer 输入，CFM Mel 保留原波形幅度。

## 任务

- Parent job：`job-179437959895487559145-chenguanyu`。
- Task：`job-179437959895487559145-chenguanyu-master-0`。
- 日期：2026-11-11；状态 Running，节点 `szaic-mlops-npu-0007`，单 task 已分配8 NPU。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 队列 `pdgpu-sjtu-ai`；单 task，8 NPU、32 CPU、512G，自动分配节点。
- 配置：[emilia_longcat_official_22x1024_10s_20k40k_8npu.yaml](../configs/sense_cfm_ascend/emilia_longcat_official_22x1024_10s_20k40k_8npu.yaml)。
- 输出：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111`。
- 随机初始化 CFM，无 CFM 初始化 checkpoint，不续训错误的旧 CFM。
- 冻结 tokenizer checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec/ckpts/LongCatAudioCodec_encoder.pt`。
  启动时单次复制到节点 `/tmp`，通过 `LONGCAT_SEMANTIC_CHECKPOINT` 提供给8个rank。

## 与 S3 22 层基线对齐

参考[同期 S3 基线](CFM_EMILIA_S3_22X1024_10S_20K40K_20261111.md)，配置逐字段校验了
数据、duration index、source 权重、退化、所有非 tokenizer 模型参数、训练预算、
batch、runtime、推理参数均相同。差异为 LongCat tokenizer / 8192 词表及 W&B 名称。

- Emilia DNSMOS OVRL >3.4；`configs/data/emilia_ovrl340_noise_full.yaml`，14 source，8,553,229条。
- duration index 与 S3 相同：`runs/cfm_emilia_uniform_30k60k_8npu_20261009/source/duration_index.json`。
- 合并 DNS/DEMAND/ESC-US/Sound-of-Traffic 噪声和原 RIR；balanced/hard 两阶段退化。
- 22×1024，16 heads，FF multiplier 2，4 个条件卷积层；Mel 24kHz/hop256/100 channels。
- LongCat semantic：16kHz、约16.67 tokens/s、8192词表。
- 显式配置：`waveform_convention: official_pcm16_float`，`waveform_scale: 32767.0`。
- 10s 上限，超长随机截取，动态分桶；每卡76,800 Mel frames、最多128条，window65,536。
- `--step-plan 20k_40k`：20,000＋40,000，累计60,000 updates。
- Stage1 LR7.5e-5 / warmup5000；Stage2 LR1.5e-5 / warmup0。
- `cond_drop_prob=0.2`、`audio_drop_prob=0`；CFG训练条件丢弃正常启用。
- `cfg_strength` 对本次训练不适用；配置保留后续推理CFG0.5、Euler8步、10s/1s overlap。
- bf16；4 threads/rank、4 workers/rank；每10k保存，trace2步，TensorBoard与W&B offline。

## 防止幅度约定再次不一致

训练和直接 GT/noisy-token 推理共同调用 `encode_official_longcat_semantics`：
先按960 samples补齐，再将归一化16kHz浮点波形乘32767，保留原 valid lengths。
Dream目标已有的官方 wrapper 同样使用该幅度约定。
训练与两个推理入口拒绝缺少官方幅度声明的旧配置；不允许给旧checkpoint静默改约定。

正式训练启动前，在同一8卡任务中用一个进程验证 CFM前端与官方
`LongCatSemanticTarget` wrapper 的有效token逐个完全一致，包括2s、约4.44s、10s和混合batch。
不一致则任务退出，不启动8卡训练。验证文件为输出目录的
`official_frontend_verification.json` / `.log`。
本次验证已通过：单条33/74/167 tokens及混合batch的33/167 tokens均逐个完全一致。
之后执行输出目录 `source/enhance_cfm/launch.sh`，读取冻结的训练代码快照与 `config.yaml`。

启动命令：

```bash
bash runs/cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111/launch_official.sh
```

检查 `CFM_FRONTEND_READY` 的 `waveform_scale=32767.0`、
`waveform_convention=official_pcm16_float`；各rank的实际设备和幅度声明记录在
`runtime_rank*.json`。checkpoint 的 config 与 signature 也包含幅度约定。
以 `metrics.jsonl`、`latest.json`、`train.log` 记录update、速度与checkpoint。

启动核查：8个rank均已完成 `CFM_TRAINING_SETUP`，hostname均为
`job-179437959895487559145-chenguanyu-master-0`；各自 tokenizer/DSP 均在NPU，
全部记录 `semantic_waveform_scale=32767.0`、`official_pcm16_float`，累计目标20k/60k。
已完成update6，loss42.9256，第6步4.56s；conditional/unconditional loss均已记录。

## 旧结果清理

用户明确要求删除以下三个目录，已完成：

- `runs/cfm_emilia_longcat_semantic_20k40k_8npu_20261104`（约130.87GB）。
- `runs/inference_urgent26_nonblind_longcatgt_longcat_cfm60k_20261111`（约0.39GB）。
- `runs/inference_urgent26_nonblind_dream_longcat_cfm60k_20261111_retry`（约0.78GB）。

删除前停止依赖旧结果的 ASR job `job-179437670883006755157-chenguanyu`，
归档旧配置、运行元数据和已完成指标至[删除清单](LONGCAT_INVALID_CFM_CLEANUP_20261111.json)。
原始数据、官方 LongCat checkpoint、已正确使用官方幅度的 Dream LoRA 与同期 S3训练保留。
