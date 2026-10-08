# Transfusion CUDA/A800 移植（2026-10-08）

参考仓库独立放在 `dependencies/dream_transifusion/`，固定到
[`09fd15899fb700b39dbedbb4c4fedccb4dc1631f`](https://github.com/uninstiutionalized/dream_transifusion/tree/09fd15899fb700b39dbedbb4c4fedccb4dc1631f)。
当前可运行实现是本仓库的 `enhance_transfusion/`，不依赖该 checkout 的 Python 导入。
本次对齐的是参考仓库最新 **noisy-Mel prefix / full-parameter / joint-gradient** 配方。
旧 `enhance_dream/mot_*`、`configs/mot/` 和旧推理入口继续用于历史 Gaussian/Bridge checkpoint。

## 模型与参考逻辑

| 部分 | 新实现 |
| --- | --- |
| 初始化 | 语义、声学两个独立 Qwen3-0.6B Transformer，都加载 Qwen 权重、全参更新；**没有加载 SenSE CFM 权重** |
| 语义输入 | noisy waveform 的冻结 Whisper large-v3 特征，经可训练层混合与投影，接 BOS 和 clean S3 历史 |
| NTP | teacher forcing，预测下一个 S3 和 EOS；S3 code 0 有效，长度决定 padding；逐句平均再平均 batch |
| 声学输入 | 时间维拼接 `[noisy Mel; x_t]`，两段共用 100→1024 投影；只有 `x_t` 加 timestep embedding |
| 联合注意力 | 语义仅看因果语义上下文；声学每层看对应语义 K/V 和全部有效声学帧；FM 梯度回传语义 K/V、embedding、Whisper 层混合/投影 |
| Flow | 高斯起点，`x_t=(1-t)*epsilon+t*clean_mel`，均匀 t，目标 `clean_mel-epsilon`；仅 flow 段计算 FM loss，逐句平均 |
| 条件丢弃 | 每句 20% 概率屏蔽声学可见的 S3 位置；仍保留 Whisper/BOS 和 noisy Mel；不关闭 NTP，不改变 RoPE 位置 |
| 预测条件训练 | 支持真正自回归生成后有梯度重编码；当前配方概率为 0，不使用 teacher-forced argmax 冒充自由生成 |
| 推理 | noisy Whisper → KV-cache 自回归 S3（EOS/时长上限）→ 高斯 flow；默认 8 Euler 步，CFG `v_cond + .5*(v_cond-v_drop)`，ODE 全程复用语义 KV |
| 波形 | 24 kHz、100-band BigVGAN log-magnitude Mel，FFT/window 1024、hop 256；长音频 10 秒窗口、1 秒交叠 |

`use_noisy_mel: false` 的配置只去掉 noisy Mel 前缀，不去掉语义条件，也不改变 NTP。
S3 tokenizer、Whisper 主干、BigVGAN 冻结；S3 embedding/classifier 新初始化。
两个去除文本 embedding/head 的 Qwen 支路各约 440.47M 参数。

## 数据与加载

新配方 `configs/data/emilia_mls_transfusion_lang721.yaml` 从现有
`emilia_mls_dnsmos_gt34.yaml` 构建，语音仍只有 **Emilia + MLS，严格 DNSMOS OVRL > 3.4**。
音频直接引用 hankun 的 Emilia raw 和 gyw 的 MLS train split；噪声/RIR 清单和权重沿用现有配方。
本机可读 Emilia EN/ZH/DE，不能把参考服务器六语言 Emilia 的总量当成本机总量。

- 原始时长保留 **[0.5, 30] 秒（含端点）**；实际训练随机裁到最多 10 秒。
- 新清单 **8,692,284 条 / 24,727.993936 小时**，比原始质量筛选清单少两条时长超限数据。
- 英语/中文/其他语言的**期望抽样次数**为 **7:2:1**，组内每个文件等概率、有放回。
  来源权重是 `P(language_group) * source_count / group_count`，不是小时数、Emilia:MLS 比例或每批固定配额。
- 每窗口抽 65,536 个文件，按封顶时长排序组批后打乱；每参考 rank 上限 38,400 padded Mel 帧、128 句。
- 8 个参考 rank 定义一次更新的有效批量：8 张物理卡每卡一批；4 卡每卡累积两批；2 卡每卡累积四批。
  不做内部微批拆分，不经 Accelerate 二次 shard；每原始批独立 forward/backward，按句数加权。
- 每个样本 ticket 保存来源、文件序号、随机种子和下一批游标。只保存**已经消费**的游标，prefetch 不计入。
  同一 ticket 重现同一文件、裁剪和退化；解码失败直接报错，不另抽随机文件改变分布或帧预算。
- 路径和按相同顺序排列的 float32 时长采用只读 mmap，spawn worker 不复制几百万个 Python 字符串。

从仓库根目录生成/检查索引（只读现有 JSON 元数据，不遍历、复制或解压音频）：

```bash
python scripts/prepare_transfusion_data.py
```

输出位于被 Git 忽略的 `configs/manifests/transfusion_lang721/` 和
`configs/duration_index/transfusion_lang721/index.json`；可追踪 YAML 记录实际来源权重。
脚本可重复运行；原始清单或时长变化时要求使用新输出目录。
原先按小时数抽样的 `emilia_mls_dnsmos_gt34.yaml` 保留给旧入口。

## CUDA 实现选择

运行环境为 `dream-gsr-train`（PyTorch/torchaudio 2.8、CUDA 12.8、A800）。
CUDA SDPA 支持原逻辑的因果/混合/padding mask。对于带 mask 的 GQA，展开 K/V 以允许
memory-efficient CUDA kernel；不强行使用只支持 Flash/math 的 native GQA 路径而退回二次内存的 math attention。
无 CANN 的 query-axis mask 实体化、NPU fused RMSNorm/增量解码或 `torch_npu` 依赖。
Mel、Whisper log-Mel、S3 log-Mel 和重采样都在 GPU float32 执行，Transformer 用 bf16 autocast。
可训练参数和 Adam 状态保持 fp32，CUDA 使用 fused AdamW，多卡由 torchrun/Accelerate 使用 NCCL。
本机已有 S3 ONNX 文件由 `s3tokenizer` 转成冻结的 PyTorch 模型运行。
训练环境已补齐 TensorBoard 2.21，`requirements.txt` 同步声明依赖，`pip check` 通过。

另提供可选的变长 FlashAttention、Triton RMSNorm/RoPE 和 DDP 梯度 bucket 复用。
实现、可选配置、已测算子结果及卡空闲后的完整两卡复测命令见
[工程优化与复测](TRANSFUSION_OPTIMIZATION.md)。已完成双 A800、无累积实测：固定每卡 40×10 秒
从 9.432 降到 4.845 秒/步；正式入口动态 batch 从 9.149 降到 4.786 秒/步。
默认配置保留 SDPA/eager；用 `*_fast_stage1/2.yaml` 或 `*_fast_benchmark.yaml` 显式启用。

## 训练、续训、推理

| 阶段 | 更新范围 | semantic / acoustic 峰值 LR | 两支路 warmup | 退化 |
| --- | --- | --- | --- | --- |
| Stage 1 | 0 → 100,000 | 5e-5 / 1e-4 | 2,000 | balanced |
| Stage 2 | 100,000 → 300,000（新增 200k） | 1e-5 / 2e-5 | 0 | hard |

两支路分组 cosine schedule，最低比例 0.1；Stage 2 保留模型、Adam 状态和数据游标，重新开始阶段调度。
保存间隔沿参考新配方为 **1,000 更新**。记录 JSONL、TensorBoard、离线 W&B：NTP/FM loss、token accuracy、
条件占比、两支路 LR、梯度范数、帧数、消费音频小时、耗时、显存、生成 token 数和截断计数。
沿用此前暂不增加验证集的决定，当前配置 `valid_every: 0`；参考的训练录音 diagnostic fixture 仍可显式启用，不能当独立验证集。

```bash
conda activate /hpc_stor03/sjtu_home/guanyu.chen/miniconda3/envs/dream-gsr-train
export PYTHONNOUSERSITE=1
python scripts/train_transfusion_two_stage.py --num-processes 4 --dry-run
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train_transfusion_two_stage.py --num-processes 4
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train_transfusion_two_stage.py --num-processes 4 --resume
```

控制器启动前打印解析后的参数；默认输出为 `runs/transfusion_a800_prefix/{stage1,stage2}`。
`--output-root` 指定新实验目录，`--no-noisy-mel` 选择消融配置。控制器本身只运行一份，不要包在 torchrun 里。
不自动把大权重复制到临时目录。

checkpoint 包含可训练参数、Adam、调度位置、每 rank 的 Python/NumPy/Torch CPU/当前 CUDA RNG 和消费游标；
`latest.json` 原子指向已完成的 checkpoint。续训需保持物理卡数、数据索引、模型条件设置和同阶段调度一致。
旧 MoT Gaussian/Bridge checkpoint **不能直接 resume 到新架构**，继续使用原入口；新实验从 Qwen 初始化。

```bash
CUDA_VISIBLE_DEVICES=0 python -m enhance_transfusion.inference \
  --checkpoint runs/transfusion_a800_prefix/stage2/latest.json \
  --input /path/to/noisy_audio --output-dir runs/transfusion_a800_inference \
  --device cuda --steps 8 --cfg-strength 0.5
python -m enhance_transfusion.inference \
  --checkpoint runs/transfusion_a800_prefix/stage2/latest.json \
  --export runs/transfusion_a800_prefix/stage2/inference.pt
```

推理导出不含优化器，仍需要配置引用的本地 Qwen/Whisper/BigVGAN 基座文件，不能用于续训。

## 验证记录

行为测试覆盖因果隔离、EOS/有效长度、token-only CFG、自由生成、跨支路 FM 梯度、joint/split attention
前后向等价、梯度检查点、4/8 rank 抽样等价、游标恢复、阶段切换和 Adam 状态保存。
另测实际音频的 worker/crop/退化重放、紧凑清单、语言比例及原始时长边界；旧 MoT/数据测试一起回归。
本次通过 **87 项 CPU 测试 + 2 项 CUDA 测试**，包括与固定参考 checkout 直接比较 forward、指标和全部参数梯度。

```bash
CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1 python -m pytest -q \
  tests/test_transfusion*.py tests/test_mot_transfusion.py tests/test_mot_gse.py \
  tests/test_emilia_mls_manifests.py tests/test_heterogeneous_dataloader.py
CUDA_VISIBLE_DEVICES=6 python scripts/verify_transfusion_a800.py \
  --output-dir outputs/transfusion_a800_verification
```

2026-10-08：真实 Qwen/Whisper/S3 权重 + 实际英/中文 Emilia 录音，A800 上 batch 2、每句 1 秒，
完成两次全参更新及自由 AR → 2 Euler 步（CFG .5）→ BigVGAN，输出有限，峰值 allocated 显存 16.28 GiB。
CPU/CUDA noisy Mel 最大误差 6.4e-4，Whisper Mel 最大误差 3.5e-5。
记录为 `outputs/transfusion_port_20261008/a800_real/verification.json`。
这是执行正确性验证；新随机 S3 head 生成到长度上限属预期，不代表增强质量。
尚未启动正式训练。随后已完成完整 38,400 帧预算的双卡短跑测速，见下文。

正式 `enhance_transfusion.train` 入口另完成双 A800/NCCL 检查：使用小型 Qwen 兼容权重、真实
冻结 Whisper/S3、真实 Emilia 数据，4 个参考 rank 映射到 2 张卡，每卡累积两批。
第 1 步保存后启动新进程恢复至第 2 步，与另一次不中断的两步运行比较：
**256 个权重/Adam/RNG 张量完全一致，模型权重最大差为 0**；调度、数据游标、路径和样本种子也完全一致。
结果位于 `outputs/transfusion_port_20261008/ddp_resume_comparison.json`，相关配置和日志在同目录。
这验证了 checkpoint 和 worker/prefetch 数据重放；完整模型和正式帧预算的长跑仍属于后续训练验证。

2026-10-08 按用户要求在 GPU 6、7 上使用真实全尺寸模型、每卡 38,400 帧预算、**不累积（1）**
完成 8 次更新。前两步预热后，平均 **10.672 秒/步**，范围 **8.592–13.171 秒**；
单卡峰值 allocated **41.648 GiB**、reserved **52.199 GiB**。前 6 步每卡约 40 条 × 10 秒，
后两步每卡 53/57 条、约 7.5/7.1 秒。耗时包含数据等待、Whisper/S3 前端、前后向、NCCL 和 AdamW。
数据等待平均 26 ms，短跑无 OOM、loss/梯度有限，已退出并释放两卡。
详细逐步记录见 [测速报告](../outputs/transfusion_2xa800_noaccum_20261008_193456/REPORT.md)。
本次测速配置将 `reference_world_size` 设为 2，使两卡每次更新各执行一个原始 batch；
正式配置仍保留参考的 8-rank 有效批量定义。`--benchmark --stop-after-updates 8` 只写日志和指标，
不保存 checkpoint，保持原 100k 学习率日程。该短跑不代表 hard 退化或长期运行的平均吞吐。

随后完成两卡无累积的分段 profiling：复用同一批真实录音，预热 1 步后计时 3 步，
每卡 40 条 × 10 秒为 **9.388 秒/步**；改为 16 条 × 6 秒为 **2.043 秒/步**。
40×10 秒时前端约 0.422 秒、条件/语义/声学前向合计 2.175 秒、反向（含重计算/NCCL）6.761 秒、
优化器 0.029 秒。Whisper/S3/Mel/双支路均在 GPU，Qwen 使用 bf16 memory-efficient SDPA，未回退 math attention。
仅计算消融关闭 noisy Mel 时间前缀后，同负载为 5.853 秒；此消融没有应用到正式配置。
旧 Stage 2 每卡 batch 16、平均约 6 秒，每步单卡音频量约为当前 40×10 秒的四分之一。
分段测试不含磁盘取数和在线退化等待，不能替代上一段完整入口的动态 batch 测速；
详细内核、历史对比及限制见 [耗时定位报告](../outputs/transfusion_profile_20261008/REPORT.md)，
可用 `scripts/profile_transfusion_a800.py` 复现。
