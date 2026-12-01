# GSE baseline sources and Ascend status

> 2026-11-30归档说明：本文引用的闲置smoke/debug/性能测试原输出已清理，小型配置和日志摘要保留。见[本次清理记录](inventory_20261130/CLEANUP.md)。

本记录对应 2026-11-26 对四个语音增强名称的官方来源核查。URGENT 输入统一为
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。

## 2026-11-27 本地补齐 RE-USE / RT-SEMamba

用户要求只用本地卡。待排队 VC smoke `job-179576121989270839471-chenguanyu` 已取消。
本次后续评测使用本地 Docker；没有提交新的 VC 任务。统一完整表格由
[`all_baseline_metrics.md`](../gse_baseline/runs/gse_baseline_urgent/all_baseline_metrics.md)
生成，JSON/CSV 同目录；空白指标表示尚未完成，不能当作最终值。

- 计划：[`local_reuse_rt_eval_plan_20261127.json`](../gse_baseline/runs/gse_baseline_urgent/local_reuse_rt_eval_plan_20261127.json)。
- 控制器：`gse_baseline/run_local_baseline_evals.py`；优先在 `npu-smi` 没有运行进程的本地卡上启动后续评测，按可用卡数并行。另允许已明确分配给本次评测的物理 NPU4 同时运行最多两个本任务的评测容器；每次新增前通过 `docker top` 核对该卡全部 NPU 进程归属，出现其他任务则不叠加。状态和日志写入各模型的 `local_{asr,quality}_state.json`、`local_{asr,quality}.log`。不会仅凭其他卡显存有余量就新增任务。
- 节点：`szaic-hpc-debug-0003`；后续质量/ASR 每个容器 1 张 NPU、逻辑卡 0，物理卡写在状态文件。
- 纯评测 learning rate、warmup、`cond_drop_prob`、`cfg_strength` 均不适用。UTMOS batch=1、NISQA batch=8、DNSMOS CPU ONNX 8 workers。OWSM v3.1 EBF、beam=5、batch=1、官方语言标签，`CAcc=1-CER`。
- ASR checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf`。质量镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`；ASR 镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`。
- 每组目标均为 1023 条。推理结束后先核对完整 ID、可读性及有限值；汇总再核对三份质量 CSV 和 ASR 条数。每组完整结果写入 `metrics_summary.json` 和可导入 W&B 的 `wandb_evaluation_metrics.json`。

| 模型 | 推理配置/权重（相对于 gse_baseline） | 输出（相对于 gse_baseline/runs/gse_baseline_urgent） | 本次状态 |
|---|---|---|---|
| NVIDIA RE-USE | `reuse/official_model/model.safetensors`；8 kHz、10 秒分块、batch=4、Mamba scan | `reuse_full_8k_b4_20261126/` | 推理和质量完成；ASR 已在本地 NPU4 启动，容器 `a30f17dc575c8cee0af88e36090f5dc0d06071514c603291159cfa072c118b49` |
| RT-SEMamba KD1 | `rt-semamba/recipes/KD1/KD1.yaml` + `rt-semamba/ckpts/g_00766000.pth`；16 kHz、2 秒切块、batch=1 | `rt_semamba_kd1_urgent2026/` | 推理 1023/1023 完成；质量已在本地 NPU4 启动，容器 `cdf2d2b79cde9544f2f9d8861e7da28c9bcd49f9b09b90d8806f2d4172cb6124`；ASR 在接续队列 |
| RT-SEMamba KD8 | `rt-semamba/recipes/KD8/KD8.yaml` + `rt-semamba/ckpts/g_00259000.pth`；16 kHz、2 秒切块、batch=1 | `rt_semamba_kd8_urgent2026/` | 4 个本地分片推理中；质量和 ASR 在完整推理结束后接续 |

RT-SEMamba 的本地入口是 `gse_baseline/rt-semamba/local_inference.py`：STFT/iSTFT 在 CPU，模型在 NPU；每个 2 秒块独立计算，重叠 200 samples，采用 Hann 权重合成。
**这个分块方案不保留跨块 Mamba 状态，不能称为与上游 stateful streaming 或整句推理等价。** 本次表格明确标记 `2 s chunks`。
KD1 父容器为 `ai_chenguanyu_gse-rt-semamba-kd1-r3`（物理 NPU4）；KD8 父容器为
`ai_chenguanyu_gse-rt-semamba-kd8-s0` 至 `s3`（物理 NPU0/2/3/7）。继承的 KD8 任务与部分常驻服务共享卡；后续评测只接续空闲卡。
CPU 对照脚本 `gse_baseline/check_rt_semamba_saved_audio.py` 比较同一切块方案的 CPU 输出与已保存的 NPU PCM16；结果写入各输出目录 `cpu_saved_npu_parity.json`，不把这项检查冒充官方 streaming 等价性检查。
KD1 的 `fileid_1`、`fileid_7` 已完成对照：相关系数分别 `0.9999959`、`0.9999970`，RMSE `1.066e-4`、`1.913e-4`，最大局部差 `0.02249`、`0.06177`。CPU 模型输出为有限值；PCM16 编码前峰值超过 1，会发生饱和，不能把高相关系数解读成逐样本严格相等。KD8 对照仍在运行，以其落盘记录为准。

RE-USE 1023 条完整质量指标：SIG **3.400**、BAK **4.007**、OVRL **3.110**、P.808 **3.240**、UTMOS **2.513**、NISQA MOS **3.653**。
逐条与汇总文件位于 `reuse_full_8k_b4_20261126/eval_ascend/{_dnsmos,_utmos,_nisqa}.{csv,json}`；ASR 尚未完成时不填 WER/CER/CAcc。

## NVIDIA RE-USE

- 官方仓库/模型卡：`https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE`
- 本地代码：`gse_baseline/reuse/official_model/`
- 本地权重：`gse_baseline/reuse/official_model/model.safetensors`
- SHA-256：`06badaf4029b297f97f7fe48d62990b48d5482608210df577354e0d4e0ed70e1`
- 参数量：9,607,747；严格加载 1416 个 safetensors tensor 成功。
- 本地入口：`gse_baseline/reuse/local_inference.py`
- 兼容实现：`gse_baseline/mamba_compat.py`，使用分块向量化状态递推；这是 Ascend/CPU 参考实现，未宣称与 CUDA fused kernel 的性能等价。

## NVIDIA Real-time RE-USE

- 官方模型仓库：`https://huggingface.co/nvidia/Real-time_RE-USE`
- 本地代码/权重：`gse_baseline/realtime_reuse/`
- 权重：`gse_baseline/realtime_reuse/model.safetensors`
- SHA-256：`6eac4e8cc721f99a22cde7eac3c9f8e2826ced5dc8a4234fd1977de1ec0d3ade`
- 离线模式的官方参数约定是 `Exit_layer=12`、`look_ahead_frames=0`；完整 URGENT 输出已生成。

## SEMamba

- 官方仓库：`https://github.com/RoyChao19477/SEMamba`（本地提交 `750ff5d`）
- 本地代码：`gse_baseline/semamba/`
- 权重：`gse_baseline/semamba/ckpts/SEMamba_advanced.pth`
- SHA-256：`f68a1aaa2b5cdf6a4f8ef87e1534edd83c523135ba0ecaddeadce6f35c8c4142`
- 权重结构为 `generator`；Ascend fallback 构造后严格加载结果为 `missing=0, unexpected=0`。
- 官方 `mamba_ssm/selective_scan_cuda` 仅支持 CUDA；本地 `models/mamba_compat.py` 接入纯 PyTorch fallback。该 fallback 已完成有限性和权重加载检查，但尚未作为批量 URGENT 评测路径报告指标。

Real-time SEMamba 的本地 checkpoint 为 `gse_baseline/rt-semamba/ckpts/g_00259000.pth`
（SHA-256 `c97bc702d2840f1173ef221e92600a331dbbde64c5a70399f39ef85d4804935b`）和
`g_00766000.pth`（SHA-256 `7d76e2c5f322cc0dd58abd0b9b371890b29c3710d7833cdfebb46a823961f5cc`）。

## LIFT-SE-U

截至 2026-11-26 的复核，仍没有找到能确认的官方仓库、模型卡或 checkpoint。检索证据如下：

- GitHub REST repository search `q="LIFT-SE-U"` 返回 3 个同名字符串但均为电梯/前端项目；`q=LIFTSEU` 返回 0；`q=LIFT speech enhancement` 仅返回 `Yifei159/lifting-unet-audio-samples`（补充音频，不是 LIFT-SE-U 实现）和一个无关的学生项目。
- GitHub REST commit search `q="LIFT-SE-U"` 返回 0；代码搜索接口在无认证时返回 401，不能把代码搜索结果当作已验证来源。
- Hugging Face 公共 API 镜像 `https://hf-mirror.com/api/models?search=LIFT-SE-U`、`search=LIFTSEU` 均返回空列表；`search=speech%20enhancement` 的公开结果没有 LIFT-SE-U。
- ModelScope 公共模型检索没有返回可核验的 LIFT-SE-U 模型条目。
- 公开的 speech-enhancement 资源清单（`cyrta/awesome-speech-enhancement`、`sorenchiron/Awesome-Speech-Enhancement`、`nanahou/Awesome-Speech-Enhancement`、`WenzheLiu-Speech/awesome-speech-enhancement`、`haozh7109/Speech-enhancement-methods`）中没有 `LIFT-SE-U` 或 `LiftSeU` 条目。

因此 `gse_baseline/semamba_lift_se_u/` 只是 SEMamba 候选副本，不能标记为 LIFT-SE-U 官方实现，也不能用其结果冒充 LIFT-SE-U。当前仍需要用户提供该模型的论文、作者主页、确切仓库或 checkpoint URL 才能继续下载、建环境和评测。

## AnyEnhance / “AnyEnhance2”

- 找到的唯一公开仓库：`https://github.com/viewfinder-annn/AnyEnhance-v1`
- 本地提交：`gse_baseline/anyenhance2/repo/`，commit `0d30ed4`
- 这是 CCF-AATC 2025 的 45.68M 轻量 baseline，不是论文中更大的 AnyEnhance 模型，也没有独立的 “AnyEnhance2” 官方仓库。
- 官方 baseline checkpoint：
  `https://aishell-jiaofu.oss-cn-hangzhou.aliyuncs.com/ccf2025/aatc_track1/baseline/epoch-83-step-200000-loss-4.4187.tar`
- 依赖的 DAC 权重：
  `https://huggingface.co/descript/descript-audio-codec/resolve/main/weights.pth?download=true`
- 本地环境规格：`gse_baseline/anyenhance2/conda-spec.yml`
- `facebook/w2v-bert-2.0` 和 DAC 官方 `weights.pth` 已从 ModelScope 的等价镜像取得并完成
  CPU smoke；但 AnyEnhance 自身的 challenge checkpoint 仍被 OSS 源站重置/拦截，故尚未
  报告 AnyEnhance URGENT 指标。

## 运行状态

已提交 RE-USE 单 NPU smoke：`job-179562825970842902747-chenguanyu`，镜像
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`，单 task、1 NPU、
输入 `fileid_1.flac`、1 秒分块。提交时任务处于 `Pending`，原因是
`pdgpu-sjtu-ai` 当前 NPU 已全部分配；尚未产生运行日志或输出。该任务不涉及训练，
学习率、warmup、`cond_drop_prob` 和 `cfg_strength` 均不适用。

`realtime_reuse_infer` 已从 `semamba_infer` 完成独立 Conda clone，解释器为
`/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/realtime_reuse_infer/bin/python`；
对应可复现规格仍在 `gse_baseline/environments/rt_semamba_infer.yml`。AnyEnhance 的
`anyenhance2` 也已建立独立 clone（解释器为
`/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/anyenhance2/bin/python`），但其
完整上游依赖和推理仍被官方 challenge checkpoint 缺失阻塞；不使用其他模型权重替代。

在有可用 NPU 前，不把纯 CPU 参考路径的耗时当作正式性能，也不生成批量 URGENT 指标。

补充验证：Real-time RE-USE 已在 Ascend CANN 8.2 容器中完成单条 NPU smoke（输入
`gse_baseline/runs_smoke_input.wav` 截取 0.1 s，`Exit_layer=12`、`look_ahead_frames=0`），
输出为 `gse_baseline/runs/smoke/realtime_reuse_npu_scan.wav`，44.1 kHz、4410 samples，
文件可读且为有限值。该结果只确认 NPU 路径可运行，不代表 URGENT 全集指标或吞吐。

本地 CPU 参考验证补充：

- SEMamba `SEMamba_advanced.pth`：1 秒随机输入完成 forward，输出形状为
  `(1, 201, 41)`，全为有限值；模型约 2.26M 参数。
- RE-USE `model.safetensors`：严格加载后，0.1 秒 URGENT 音频的本地输出已写出，
  输出为 44.1 kHz、4410 samples、全为有限值（`/tmp/reuse_short_out2.wav`）。
- RE-USE Mamba fallback 在小张量上与逐帧参考递推最大绝对误差约 `7.5e-9`；长序列
  使用两帧分块，并在 prefix underflow 时逐帧回退，避免产生 NaN。该实现是正确性
  参考路径，不能据此推断 NPU 性能。

## RE-USE NPU parity and throughput probe

在本地 CANN 8.2 镜像中用官方 `model.safetensors` 对同一段 0.5 秒、8 kHz 输入做了
CPU/NPU 对照。NPU 使用 `MAMBA_COMPAT_MODE=scan`，CPU 使用相同的纯 PyTorch
实现；两端均输出有限值，输出长度为 4000，样本相关系数 `0.9999985`，平均绝对差
`2.76e-6`。0.5 秒片段的端到端时间为 NPU 约 40.3 s、CPU 约 42.5 s；10 秒片段
NPU 约 52.6 s。当前瓶颈是 30 层双向 TF-Mamba 的非 fused 兼容实现，NPU 没有得到
可接受的 fused selective-scan 加速，因此没有把这条路径扩展成 1023 条正式指标。

为减少逐文件调用开销，新增 `gse_baseline/reuse/batch_inference.py`，按相同长度的
10 秒分块批处理；2 条 smoke 输入均成功生成 8 kHz、有限值 WAV。这个脚本只改变
批处理方式，不改变模型权重和 STFT 约定；正式 URGENT 指标仍需在可接受的吞吐或
官方 Ascend selective-scan 实现可用后再生成。

## 本地批量 URGENT 任务（更新于 2026-11-26）

三套已有权重的模型已通过独立 Docker 容器在本机 Ascend 上启动批量推理，输入固定为
上面的 1023 条 `fileid_*.flac`：

- RE-USE：`runs/gse_baseline_urgent/reuse/`；容器使用 NPU 0。官方 30 层双向
  TF-Mamba 的纯 PyTorch fallback 在高采样率输入上非常慢，已停止全集任务，避免把
  未完成的部分误当作指标。入口新增 `--model-sr 8000` 和 `--dtype`，但 0.1 秒 smoke
  仍需约一分钟，不能据此宣称可接受的全集吞吐。
- Real-time RE-USE：`runs/gse_baseline_urgent/realtime_reuse/`；容器使用 NPU 1，
  离线参数 `exit_layer=12`、`look_ahead=0`，当前任务改为 `--model-sr 8000`，并在
  每条音频后释放 NPU cache 以避免不同长度造成碎片化 OOM。重采样恢复阶段已同步
  恢复保存采样率，批处理会检查输出采样率和帧数并自动重做旧的错误文件。
- SEMamba：`runs/gse_baseline_urgent/semamba/`；容器使用 NPU 2，官方模型采样率
  16 kHz，入口会按官方配置重采样；对长音频使用默认 10 秒、50% 重叠分块并在
  每条音频后清空 NPU cache，避免整段长序列 OOM。

Real-time RE-USE 和 SEMamba 的本地 Ascend 推理已经完成各 1023 条输出。输出目录和
完整性检查如下：

- `gse_baseline/runs/gse_baseline_urgent/realtime_reuse/`：1023 条，保留每条输入的
  原采样率，抽样读取均为有限值。
- `gse_baseline/runs/gse_baseline_urgent/semamba/`：1023 条，16 kHz，抽样读取均为
  有限值。

两套模型的质量评测已经在本地 Ascend Docker 中完成，结果分别写入各自目录下的
`eval_ascend/`。DNSMOS 使用稳定的 CPU ONNX provider（当前镜像没有可用 OM，CANN
ONNX provider 会触发 `free(): invalid pointer`），UTMOS/NISQA 使用 NPU。质量评测
只在完整 1023 条输出上运行。结果为：

| 模型 | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | P.808 | UTMOS | NISQA MOS |
|---|---:|---:|---:|---:|---:|---:|
| Real-time RE-USE | 3.253 | 4.026 | 2.989 | 3.182 | 2.127 | 3.483 |
| SEMamba | 2.343 | 3.300 | 2.029 | 2.696 | 1.303 | 1.277 |

Real-time RE-USE 的 OWSM 已完成（ESPnet Ascend 镜像、两张 NPU）：WER `0.3720`、
CER `0.2288`、CAcc `0.7712`，结果在
`realtime_reuse/eval_ascend/urgent2026/urgent2026_metrics.json`。SEMamba 的 OWSM
阶段已在稳定的本地 NPU 2 默认映射上完成，结果在
`semamba/eval_ascend_npu2_generic/urgent2026/urgent2026_metrics.json`：WER `0.7213`、
CER `0.5738`、CAcc `0.4262`。此前尝试把 NPU 2、3 显式索引并行运行时触发了 CANN
507035，因此该异常目录不参与评分。
AnyEnhance-v1 的官方 challenge checkpoint 仍无法从 OSS 获取，因此没有生成伪造结果。

AnyEnhance-v1 checkpoint 可用性复核（2026-11-26）：官方地址
`https://aishell-jiaofu.oss-cn-hangzhou.aliyuncs.com/ccf2025/aatc_track1/baseline/epoch-83-step-200000-loss-4.4187.tar`
的 HTTPS 请求被 reset，HTTP 返回 503/Web Filtering。上游 [issue #4](https://github.com/viewfinder-annn/AnyEnhance-v1/issues/4)
中维护者说明比赛结束后 baseline 可能已下线（2025-12-04），2025-12-22 仍报告无法下载。
GitHub release `v0.1_aatc_testset` 只有测试集压缩包，无 checkpoint asset；完整 git 历史也没有
`model.pt` 或 checkpoint archive。ModelScope 的 `Name=anyenhance` 查询仅返回
`amphion/anyenhance`（`epoch-1-step-300000-loss-4.3083/model.pt`，360M self-critic），
与目标 45.68M baseline 不同，未使用。

评测 smoke 已验证：当前评测镜像没有 `sig.om/P808.om`，而 DNSMOS 的 CANN ONNX
ExecutionProvider 会触发 `free(): invalid pointer`；`scripts/eval_quality_ascend.py`
现在在 OM 不存在时自动使用稳定的 CPU ONNX provider，UTMOS/NISQA 仍使用 NPU。NISQA
使用完整 `evaluation/NISQA/weights/nisqa.tar`（`nisqa_mos_only.tar` 不包含四个维度列）。

RE-USE 批处理吞吐复核（2026-11-26）：在本地 Ascend Docker 镜像
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6` 中，使用官方
`model.safetensors`、`MAMBA_COMPAT_MODE=scan`、8 kHz 重采样和 batch size 4，处理前 10 条
URGENT 音频（92.46 秒、15 个 10 秒分块）耗时 369 秒，生成 10/10 个有限值 WAV。NPU 3 的
模型进程约占 45.8 GB HBM，AICore 约 100%。按全集 8035.34 秒线性估算约需 8.9 小时；由于
Ascend 上没有 NVIDIA 的 fused selective-scan，当前纯 PyTorch fallback 不适合生成正式
1023 条全量指标。10 条基准输出保留在
`gse_baseline/runs/reuse_batch_b4_10_20261126e/output/`，不作为正式质量评测。

随后已在本地 Docker 启动完整 RE-USE 推理：容器
`ai_chenguanyu_gse_reuse_full_8k_b4_20261126`，固定映射宿主机 NPU 3，使用
`MAMBA_COMPAT_MODE=scan`、`--model-sr 8000`、10 秒分块、batch size 4 和官方
`official_model/model.safetensors`。输入是固定 URGENT 目录 1023 条音频，输出目录为
`gse_baseline/runs/gse_baseline_urgent/reuse_full_8k_b4_20261126/`。启动时输出为 0 条；
该任务完成并通过文件数、采样率、有限值检查后，才会进入统一质量和 ASR 评测。
