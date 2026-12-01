# OmniASR-CTC + CFM canonical URGENT2026 评测

## 配置

- checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/ctc_latent_cfm_20k40k_canonical_20261125/stage2/model_60000.pt`
- 输入：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`，1023 条
- 输出：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_ctc_latent_cfm60k_20261130_retry2`
- 结构：冻结 OmniASR-CTC-300M-v2 最后一层 hidden state，经 `1024 -> 768 -> 512` 投影进入 22 层 CFM
- 推理：CFM 8 步，`cfg_strength=0.5`，10 秒窗口、1 秒重叠；BigVGAN 使用本地有效权重目录
  `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x`
- 训练记录：stage2 LR `1.5e-5`，warmup `0`，`cond_drop_prob=0.2`

## 结果

| DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | P.808 | UTMOS | NISQA MOS | CAcc | WER | CER |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.184 | 3.821 | 2.848 | 3.388 | 1.742 | 2.662 | 0.6516 | 0.5325 | 0.3484 |

质量明细位于输出目录的 `eval_ascend/_dnsmos.json`、`_utmos.json`、`_nisqa.json`；ASR 明细位于
`eval_ascend/urgent2026/urgent2026_metrics.json`。

## 任务

- 推理重试：`job-179604178250883536577-chenguanyu`，单任务同节点 4 NPU，完成 1023/1023。
- 质量评测：`job-179604585971647578794-chenguanyu`，`eval-ascend-cann8.2-v2`，唯一音频目录扫描，完成。
- ASR：`job-179604804719363113521-chenguanyu`，`ascend-espnet-cann8.2`，4 NPU，完成 1023/1023。

首个推理任务因 checkpoint 中保存的旧 BigVGAN 路径不存在而失败，保留在
`runs/inference_urgent26_ctc_latent_cfm60k_20261130` 作为错误记录；重试通过 `--vocoder-path` 覆盖为上述有效路径。
