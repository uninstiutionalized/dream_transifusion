# URGENT Transfusion 10k / 20k / 30k / 40k 评测

> 2026-11-06：此 Qwen3-0.6B 实验按用户要求暂不继续，训练结果已清理。
> 本文登记的两个历史推理结果根目录在本次清理前已不存在；下文仅保留历史计划与作业记录，
> 不代表当前仍有任务运行或结果可用。清理说明见[近期实验汇总](RECENT_EXPERIMENTS_OVERVIEW_20261106.md)。

本轮对 Transfusion 的四个 Stage 1 checkpoint 做端到端评测。输入固定为
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`，
共 1023 条。模型从 noisy 音频通过自身语义支路自回归生成 S3，再生成 Mel、经 BigVGAN 合成音频。
这里没有外接 Dream，不能把本轮描述为“固定 Dream 2 步语义 token 的 CFM 权重对照”；
该 CFM 对照见 [CFM 汇总](URGENT_CFM_SUMMARY_20261015.md)。

## 配置

- 四份权重均来自 `runs/transfusion_fast_8npu_20261009/stage1/model_{10000,20000,30000,40000}.pt`。
- 源训练配置：`runs/transfusion_fast_8npu_20261009/stage1/config.json`；语义/声学峰值 LR `5e-5 / 1e-4`，warmup 各 2000，`cond_drop_prob=0.2`，`pred_condition_prob=0`。
- 纯推理不运行优化器、warmup 或随机条件丢弃，训练目标步数不适用。
- 命令行显式指定 FM 8 步、`cfg_strength=0.5`、temperature 0、最大窗口 10 秒、重叠 1 秒。
- CFG null 分支屏蔽 S3 K/V，保留 Whisper/BOS/noisy Mel。`use_noisy_mel=true`。
- 单卡 batch 1；每个 VC job 是一个 task、4 张同节点 NPU；按文件分成四片，无跨节点通信。
- seed 为 shard 内排序索引从 0 起，每个 chunk 再加 chunk 索引；与已有 30k 设置一致。
- checkpoint 先复制到 `/tmp/transfusion-urgent.*/model.pt`，四个进程从本地副本加载。

## 已提交作业

相对路径均以 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr` 为根。

| checkpoint | 作业用途 | Parent job ID | 固定节点 | 资源（NPU/CPU/内存） | 输出 |
| --- | --- | --- | --- | --- | --- |
| 10k | 推理 | `job-179206620051792890246-chenguanyu` | `szaic-mlops-npu-0004` | 4 / 40 / 384 GiB | `runs/inference_urgent26_nonblind_transfusion_full_20261015/transfusion_10k` |
| 20k | 推理 | `job-179206625849335974671-chenguanyu` | `szaic-mlops-npu-0003` | 4 / 40 / 384 GiB | `runs/inference_urgent26_nonblind_transfusion_full_20261015/transfusion_20k` |
| 30k | 复用已有音频/质量分数，补 ASR/CAcc | `job-179206720509396137498-chenguanyu` | `szaic-mlops-npu-0003` | 4 / 32 / 256 GiB | `runs/inference_urgent26_nonblind_transfusion_30k_20261014/eval_ascend/urgent2026` |
| 40k | 推理 | `job-179206661767018023834-chenguanyu` | `szaic-mlops-npu-0008` | 4 / 40 / 384 GiB | `runs/inference_urgent26_nonblind_transfusion_full_20261015/transfusion_40k` |

10k/20k/40k 的实际 task 已确认各为单节点 4 NPU，12 个推理进程均已输出 `TF_INFER`。
30k 的 ASR 已排队到 20k 所在节点，等同节点四卡释放后运行；当前三组推理合计占 12 NPU。三个新推理任务使用镜像
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`；
ASR 使用 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`。
所有任务挂载 `/aistor/sjtu/hpc_stor01/home/chenguanyu` 到相同绝对路径。

调度时取消了尚未开始的排队任务后重新选择节点，没有停止已运行的推理、没有删除任何产物：
40k 的旧排队 ID 为 `job-179206626246266926623-chenguanyu`、`job-179206642865116497666-chenguanyu`；
30k ASR 的旧排队 ID 为 `job-179206657242742474642-chenguanyu`、`job-179206694696392089682-chenguanyu`、`job-179206702844986309845-chenguanyu`。

## 自动后续评分

主机控制器 `scripts/watch_urgent_transfusion_eval.py` 不占 NPU 等待。
每份新推理的 `inference_meta.json` 确认完成 1023 条、checkpoint/采样设置正确且 WAV ID 齐全后，
控制器在该推理释放的同一节点提交 4-NPU OWSM ASR 任务。模型为 OWSM v3.1 EBF，beam size 5，
按官方 `text`/`utt2lang` 计算 WER、CER、`CAcc=1-CER`。

三份新推理全部完成后，在 `szaic-mlops-npu-0003` 提交一个 4-NPU 质量任务，
`scripts/run_cfm_quality_4npu.sh` 将三份输出分配到 NPU 0/1/2 同时评分。
使用 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`，
DNSMOS 使用已验证的 CPU ONNX 路径，UTMOS/NISQA 使用 NPU。
这个任务设置 `RUN_URGENT_ASR=0`，因为 ASR 已由独立的 ESPnet 镜像任务承担。
质量任务同样申请 32 CPU、256 GiB 内存；评分没有学习率、warmup、训练 `cond_drop_prob` 或训练步数。

控制器配置和动态状态：

- `runs/inference_urgent26_nonblind_transfusion_full_20261015/evaluation_plan.json`
- `runs/inference_urgent26_nonblind_transfusion_full_20261015/evaluation_state.json`：包含自动提交的实际 job ID 和完整命令。
- `runs/inference_urgent26_nonblind_transfusion_full_20261015/evaluation_controller.log`

每份输出的原始分数保存在 `eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json`、
`urgent2026/urgent2026_metrics.json`。全部完成后控制器生成本轮目录下的
`metrics_summary.json` 和 `metrics_summary.md`，覆盖 10k/20k/30k/40k。
控制器使用进程锁、持久化 job ID 防止重复提交；遇到作业失败或含糊的提交结果会退出并保留日志，
不自动重跑或覆盖已有结果。
