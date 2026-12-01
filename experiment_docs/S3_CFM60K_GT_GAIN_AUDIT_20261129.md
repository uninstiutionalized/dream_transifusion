# 自训 S3 CFM 20k＋40k Clean GT：10 条幅度复现核查

用户要求先复现 10 条，确认旧 GT 是否使用了错误的 noisy peak normalization；若确认有误，再重跑全量推理和评测。
不能仅凭旧 GT 的 UTMOS/NISQA 比 Dream 低，就判断其预处理有误。

## 来源与设置

- 旧指标：SIG/BAK/OVRL/P808 = 3.318/3.878/2.983/3.642，UTMOS=2.204，NISQA=3.356，CAcc/WER/CER=0.9120/0.1684/0.0880。
- 旧音频、逐窗口 token 及指标：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_aligned10s_gt_s3_60k_20261115`。
- 对应 Dream 结果：同一 `runs/` 下的 `inference_urgent26_aligned10s_dream_s3_60k_20261115`。
- CFM checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111/model_60000.pt`；标准 decoder 加载 EMA。
- CFM 推理配置：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/gt_s3_cfm_inference_20261115.yaml`；22 层、1024 维。
- 训练配置：`configs/sense_cfm_ascend/emilia_s3_merged_noise_22x1024_10s_20k40k_8npu.yaml`。
- noisy：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
- BigVGAN：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x`；保留已验证的 NPU padding 修复。
- 复用旧文件保存的 clean token；没有 Dream 推理或重新提取 S3。本行 DLM 应标 `不适用（Clean GT）`。
- 两路分别为 `noisy_normalization=none/peak`，其它参数相同：CFM Euler 8 步，CFG=0.5、null=`token_and_noisy`、seed=0、sway=-1、match_rms=true。
- 最大窗口 10 秒、重叠 1 秒、batch=1、FP32、24 kHz PCM16，无额外输出 peak guard。
- 推理的学习率、warmup、cond_drop_prob 均不适用；目标 10 条×2 种幅度策略，无 optimizer update。
- IDs：1、205、409、614、818、1023、296、626、331、1001。六个均匀 ID 加四个诊断样例，不能作为全量质量指标估计。

## 运行与产物

- 本地物理 NPU 7，容器内逻辑 `npu:0`，单卡；未占用其它任务的卡。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
- 入口：`scripts/probe_s3_cfm_gt_gain.py`。
- 输出：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/audit_s3_cfm60k_gt_gain_20261129`。
- 参数 `probe_plan.json`，运行/容器 ID `execution.json`，日志 `probe.log`。
- 音频分 `none/` 和 `peak/`；逐条比较 `gain_probe_results.json`，汇总 `gain_probe_summary.json`。
- W&B 可导入结构化记录 `wandb_probe_metrics.json`；未声明在线同步。

## 全量旧音频幅度核对

`audio_audit.json` 已覆盖旧 GT、旧 Dream 及 noisy 共 1023 组。

| 旧输出 | 平均 RMS | RMS/noisy 中位数 | PCM16 饱和文件数 | 平均饱和样本比例 |
|---|---:|---:|---:|---:|
| Clean GT | 0.101403 | 0.997239 | 92/1023 | 0.00008419 |
| Dream 两步 | 0.101411 | 0.997203 | 73/1023 | 0.00008277 |

两组没有论文新补测那样明显的幅度放大。

## 10 条缓存 token 重放结果

| noisy 幅度策略 | 与旧音频逐样本完全相同 | 最大绝对差 | 平均 RMSE |
|---|---:|---:|---:|
| none（原始幅度） | 10/10 | 0 | 0 |
| peak（独立峰值归一化） | 0/10 | 1.831421 | 0.198702 |

这仅排除了旧 CFM noisy 幅度问题，没有验证旧 clean token 提取前端。
容器 `f7be4f0a7fa9` 已完成；结果在 `gain_probe_summary.json`。

## 用户要求的完整修复管线重跑（10 条）

从同一配对 clean WAV 重新经过当前 `OracleTokens` 提取 token，再走 `enhance_one_file`、CFM 和 BigVGAN。
不复用旧缓存 token。noisy 原始幅度、CFM60k EMA、CFG=0.5/token_and_noisy、8 步、seed=0、10s/1s 均显式固定。
当前 clean 前端为 mono → 24k → 整条 peak normalize → 16k → 对齐分窗 → S3。

- 输出：上述审计目录的 `fresh_fixed_pipe/`。
- 本地物理 NPU7，实际完成容器 `b882300db0ef`，镜像、batch 和模型同上。首次容器 `0ca6f74d6efe` 因覆盖镜像 PYTHONPATH 导致用户 NumPy 2.x 抢先于系统 1.26，在 NPU 初始化前失败；第二次保留镜像环境后完成，失败日志单独保存。
- 入口 `scripts/infer_urgent_gt_token_cfm_4npu.py --file-ids ... --noisy-normalization none`。
- 参数和命令：`fresh_fixed_pipe/probe_plan.json`、`execution.json`。
- W&B 可导入记录：`fresh_fixed_pipe/wandb_inference_metrics.json`。
- 对两组全部 1023 条已有 manifest 核查：分窗数、token 数、输入输出长度、采样率和拼接方式无差异。
- 两组历史 CFM 配置均为相同 22×1024 模型，CFM8、CFG0.5/token_and_noisy、seed0、match_rms=true；质量和 ASR 评分入口相同。

完整修复管线已完成 10/10 条，均从 WAV 重新提取 S3：

- 新旧合计 3448 个 token，100 个位置改变，占 2.9002%；10/10 条 token 序列均有变化。
- 新旧音频 0/10 条逐样本相同，最大绝对波形差 0.997375，平均逐文件 RMSE 0.035644。
- 对照 `gain_probe_summary.json`：旧 token 经过同一当前声学后端可 10/10 逐样本复现旧音频。因此这次新增差异位于 S3 token 提取，而非 noisy 幅度、CFM 或声码器后端。
- 此结果尚不能单独区分 clean 重采样/归一化与 S3 前端设备数值差异各贡献多少，也不能仅凭波形差异断定新结果更好。
- 逐条新旧比较：`fresh_fixed_pipe/comparison.json`。

同样 10 条的旧 GT、新 GT、旧 Dream 已使用同一 CPU UTMOS/NISQA scorer 重新评分。
30 条评分记录逐条核验了组名、ID 和实际音频绝对路径。

| 条件（同一 10 条） | UTMOS | NISQA MOS |
|---|---:|---:|
| 旧 Clean GT | 1.929952 | 3.162125 |
| 当前修复 pipe，重新提取 Clean GT | 1.948476 | 3.272078 |
| 旧 Dream 两步预测 | 2.213176 | 3.860603 |

新 GT 的 UTMOS 增加 0.018523，NISQA 增加 0.109953；仍低于这些样本的 Dream 输出。
因此，已确认当前前端与旧 clean token 有差异，且对这组样本评分有影响；尚不能认定它解释了全部感知分数差距。
样本为诊断选择，不能拿 10 条均值与旧表 1023 条均值直接比较。

- 指标：`fresh_fixed_pipe/quality_cpu_probe_summary.json`、`quality_cpu_probe.json`。
- 纯评分 LR/warmup/cond_drop_prob/CFG 不适用；NISQA batch=8，UTMOS 逐条。
- 评分容器 `9bf67a68a52f`，CPU 模式；入口 `scripts/score_timuse_paper_gain_probe.py --plan .../fresh_fixed_pipe/quality_plan.json`。
- W&B 可导入记录：`fresh_fixed_pipe/wandb_quality_probe.json`。
- 10 条核查完成后，用户已授权全量重新推理和评测；见 [60k Clean GT 全量重测](S3_CFM60K_CLEAN_GT_FIXED_20261129.md)。
