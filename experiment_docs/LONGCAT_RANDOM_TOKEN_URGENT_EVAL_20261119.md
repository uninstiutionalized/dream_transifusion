# LongCat DiT 随机语义 token 消融（URGENT，2026-11-19）

## 目的

验证 LongCat CFM 的输出是否真正依赖 Dream 两步产生的 LongCat semantic token 内容。推理仍运行 Dream 两步并保留其 token 长度，但在进入 CFM 前将每个序列替换为同形状、同一 8192 词表内的固定种子随机 token。noisy Mel、CFM、采样步数、CFG、声码器和 10 秒数据管线全部保持不变。

这项实验是“随机 token 内容”对照，仍然给 CFM 一个 LongCat token embedding 条件，因此不等价于完全移除 token 条件。

## 配置和路径

- 输入：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`，1023 条
- 输出：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_random_longcat_token_cfm60k_20261119`
- Dream checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/train_longcat_semantic_dlm_stage1_8npu_dataequiv_20261110/checkpoint_step_00037500.pt`
- CFM checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/cfm_emilia_longcat_official_22x1024_10s_20k40k_8npu_20261111/model_60000.pt`
- Dream 语义步数：2；CFM Euler 步数：8
- `cfg_strength=0.5`，`cfg_null_mode=token_and_noisy`，CFM seed=0
- 10 秒窗口、1 秒 overlap、峰值归一化后 LongCat 官方 PCM16 约定
- 随机 token seed=20261119，codebook size=8192，范围 `[0, 8191]`

每条样本的随机 token 保存在对应 shard 的 `fileid_*.random_tokens.json`，Dream 原始 token 保存在 `fileid_*.tokens.json`。共 141,574 个 token，所有 shape/长度均与 Dream 输出一致，随机 token 与 Dream token 的逐位置相等率为 0.0127%。

## 任务

- 单卡 smoke：`job-179506790674410805124-chenguanyu`，Completed
- 全量推理：`job-179506836975095590018-chenguanyu`，单节点 4 NPU，Completed
- 评测路径 smoke：`job-179507035791766722176-chenguanyu`，Completed
- 质量评测：`job-179507045560098745893-chenguanyu`，Completed
- ASR 评测：`job-179507182709472738655-chenguanyu`，单节点 4 NPU，Completed

## URGENT 结果

| 条件 | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | P.808 | UTMOS | NISQA MOS | CAcc | WER | CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean GT LongCat token | 3.203 | 3.859 | 2.886 | 3.518 | 1.889 | 3.068 | 0.6784 | 0.5016 | 0.3216 |
| Dream 两步 LongCat token | 3.199 | 3.858 | 2.883 | 3.518 | 1.888 | 3.064 | 0.6762 | 0.5049 | 0.3238 |
| Dream + 随机 LongCat token | **3.200** | **3.863** | **2.886** | **3.517** | **1.887** | **3.065** | **0.6734** | **0.5010** | **0.3266** |

指标文件：

- `eval_ascend/_dnsmos.json`
- `eval_ascend/_utmos.json`
- `eval_ascend/_nisqa.json`
- `eval_ascend/urgent2026/urgent2026_metrics.json`

## 结论

随机 token 后 DNSMOS、UTMOS、NISQA 与 Dream/GT LongCat 几乎不变；ASR 也只出现小幅波动（CAcc 0.6762→0.6734，WER 0.5049→0.5010，CER 0.3238→0.3266）。在当前 60k LongCat CFM 和 `token_and_noisy` CFG 配置下，输出主要由 noisy Mel 条件和 CFM 声学路径决定，semantic token 内容没有体现出应有的控制作用。后续若要严格测“无 token 条件”，应单独做 token-null/condition-drop 对照，不能把本实验直接当成完全无 token。
