# Metis-SE、BSRNN-Flow、GAP-URGENet 调研与本地适配

## 官方来源

| 模型 | 代码 | 权重 | 固定版本 |
|---|---|---|---|
| Metis-SE | `open-mmlab/Amphion` | `Amphion/Metis/metis_se` | `26f6883110181f1dbfe95c70a7c7dbaf4de5f42a` |
| BSRNN-Flow | `urgent-challenge/urgent2026_challenge_track1` | `lichenda/icassp_2026_urgent_baseline/flow_bsrnn.ckpt` | `b1dc3ad1e86419ff0bd666f455bda7936bff0e9a` |
| GAP-URGENet | `Xiaobin-Rong/gap-urgenet` | `Xiaobin-Rong/gap-urgenet` | `fbf467378fbfd27dd8fd8d0318c05a98eb926705` |

URGENT 输入固定为 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`，共 1023 条 `fileid_*.flac`。

## 已确认的官方约定

- BSRNN-Flow：48 kHz、`n_fft=1536`、`hop_length=384`、6 层 BSRNN、官方采样器 15 步；checkpoint 的公告大小为 1,239,788,006 bytes，SHA-256 LFS oid 为 `f9201821243797fd5f9b852779040057b6f204267935712f96ccf0353cd9d438`。
- Metis-SE：24 kHz 输出；使用 `metis_base/model.safetensors`、`metis_se/metis_se_lora_32.safetensors` 和 `metis_se/metis_se_lora_32_adapter.safetensors`，官方示例 10 个 diffusion timesteps、`cfg=0.0`。
- GAP-URGENet：官方 long-form 入口使用 8 秒窗口、4 秒 hop；必须同时加载 `DeWavLM-Omni.pt`、`Adapter.pt`、`Vocoder.pt`、`Predictor.pt`、`PostNet.pt`。仓库只含 Predictor/PostNet 训练代码，生成分支依赖官方模型仓库。

## 当前落盘内容与运行状态

- BSRNN-Flow 和 GAP-URGENet 代码已拉到 `gse_baseline/sources/`。
- 通过 `hf-mirror.com` + 本机 Clash `127.0.0.1:7890` 下载；没有使用伪 checkpoint。
- 已完整校验的权重（文件大小、SHA-256）：

  | 模型 | 文件 | 大小 | SHA-256 |
  |---|---|---:|---|
  | BSRNN-Flow | `gse_baseline/weights_hf/bsrnn-flow/flow_bsrnn.ckpt` | 1,239,788,006 | `f9201821243797fd5f9b852779040057b6f204267935712f96ccf0353cd9d438` |
  | GAP-URGENet | `DeWavLM-Omni.pt` | 1,261,995,206 | `117a0ced06a2ccc41f5766bcc8da6aa43f98fdc336feb5997a5e5dfea1426738` |
  | GAP-URGENet | `Adapter.pt` | 520,092,014 | `63473a9f764e4a97971530e4d7b987f9472d7b431aee6a982f25f91bcb4d48c6` |
  | GAP-URGENet | `Vocoder.pt` | 454,994,736 | `6881d02168698de3d1083becb6b0c30d4468323f8cfed61f02afb675f4fd81b0` |
  | GAP-URGENet | `Predictor.pt` | 88,469,158 | `1e58c270c12ab953e4df32a34e4b580f780d016bee9bf5580684d6c982f77866` |
  | GAP-URGENet | `PostNet.pt` | 19,170,170 | `d401c7572451341d1482bf35a1bc2c590b9fe8c21d17f0b4b1268e0d88d1c066` |

- Metis 代码已取得。用户补充授权国内镜像失败后走代理；已下载 Metis-Base、SE LoRA/adapter、MaskGCT semantic/acoustic codec 和两套 S2A、w2v-BERT-2.0。全部文件已通过 SHA-256 校验，清单为 `gse_baseline/weights_hf/metis_bundle_manifest.json`（`status=complete`）。
- 本地 Docker（Ascend CANN 8.2 / PyTorch 2.6）：GAP 全量容器 `700e7c8a0d81` 使用物理 NPU1，已完成；BSRNN 修正版正式容器 `31ece4e28a2b` 使用物理 NPU7。
- GAP 10 条 smoke 和全量 1023 条均已完成；全量输出目录为 `../gse_baseline/runs/gse_baseline_urgent/gap_urgenet_urgent2026/full_npu1/`。
- BSRNN 旧 `full_npu2/`（136 条）及 `shard0_npu/`、`shard1_npu/` 已停止，不能用于正式评分：复数先验替代代码漏了 `sqrt(0.5)`，实、虚部方差错误地从 0.5 变成 1。已修正；旧文件只保留问题记录，后续使用 `corrected_full_npu7/`。
- 单条 GAP CPU/NPU parity：长度和采样率相同，相关系数 `0.999984`，RMSE `9.58e-5`。BSRNN 修正后使用官方 CPU complex randn 生成相同先验进行比较，且额外验证非固定种子的 CPU/NPU 先验分量方差均为 0.5；验证记录 `../gse_baseline/runs/gse_baseline_urgent/bsrnn_flow_urgent2026/corrected_parity_1s/`。

## 当前正式运行

- GAP 推理和评测均已完成：`../gse_baseline/runs/gse_baseline_urgent/gap_urgenet_urgent2026/full_npu1/`，1023/1023。逐条质量指标和 ASR 总条数已核对完整，结果见下表。
- BSRNN 修正版全量：`../gse_baseline/runs/gse_baseline_urgent/bsrnn_flow_urgent2026/corrected_full_npu7/`，NPU7，官方 15 步采样。1023/1023 已完成，推理循环耗时 2:08:23；质量和 OWSM ASR 均已完成。
- Metis-SE 全量：`../gse_baseline/runs/gse_baseline_urgent/metis_se_urgent2026/full_npu0/`，NPU0、NPU2 双分片，容器 `a3a1ca24d657`、`adef5afd9e35`；共享同一音频输出目录，文件 ID 按字典序奇偶分片，已有输出跳过。官方 10 timestep、`cfg=0.0`、24 kHz 输出。后级 S2A steps 分别为 `[40]`、`[40,16,1,1,1,1,1,1,1,1,1,1]`，CFG 分别为 0、2.5。1023/1023 推理、质量评测和 OWSM ASR 均已完成。

| 模型 | 条数 | DNSMOS SIG | BAK | OVRL | P808 | UTMOS | NISQA MOS | CAcc | WER | CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GAP-URGENet | 1023 | 3.411 | 3.947 | 3.080 | 3.637 | 2.772 | 3.407 | 0.8819 | 0.2081 | 0.1181 |
| BSRNN-Flow（修正版） | 1023 | 3.274 | 3.871 | 2.940 | 3.548 | 2.197 | 3.263 | 0.7941 | 0.3382 | 0.2059 |
| Metis-SE | 1023 | 3.472 | 3.970 | 3.160 | 3.667 | 3.033 | 3.905 | 0.7514 | 0.4030 | 0.2486 |

GAP 指标文件（均相对于其推理输出目录）：`eval_ascend/_dnsmos.json`、`eval_ascend/_utmos.json`、`eval_ascend/_nisqa.json`、`eval_ascend/urgent2026/urgent2026_metrics.json`。已汇总到 `metrics_summary.json` 和可导入 W&B 的 `wandb_evaluation_metrics.json`。

### 本地评测自动收尾

历史 `/tmp/watch_gse_baselines_20261126.sh`、`/tmp/watch_gse_final_20261126.sh` 仅用于收尾，现已结束；不再依赖它们。评测计划和结果现统一归档在 `gse_baseline/runs/gse_baseline_urgent/`，计划文件为 `../gse_baseline/runs/gse_baseline_urgent/final_eval_plan_20261126.json`：

- 质量评测容器：`a852a8d83073`，镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:eval-ascend-cann8.2-v2`。
- ASR 评测容器：`ff929fe6ff93`，镜像 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`。
- 节点 `szaic-hpc-debug-0003`，两个容器按依赖关系串行使用物理 NPU4：BSRNN quality → BSRNN ASR → Metis quality → Metis ASR。等待期间不初始化模型，不占 NPU 计算。
- 纯评测的 learning rate、warmup、`cond_drop_prob`、`cfg_strength` 均不适用；UTMOS/ASR batch=1，NISQA batch=8，DNSMOS CPU ONNX 8 workers。ASR 为 OWSM v3.1 EBF、beam=5、官方语言标签，`CAcc=1-CER`。
- BSRNN 评测输入必须为 `corrected_full_npu7/wav/`；指标保存在 `corrected_full_npu7/eval_ascend/`。Metis 输入为 `full_npu0/`，指标在 `full_npu0/eval_ascend/`。
- 每个模型先核对 1023 个 ID、推理结束标记、音频可读与有限值，评测结束再核对三份质量 CSV 和 ASR 条数；汇总写入该模型的 `metrics_summary.json`、`wandb_evaluation_metrics.json`。
- 阶段状态为 `quality_queue_state.json`、`asr_queue_state.json`；日志为 `auto_quality.log`、`auto_asr.log`。错误会写入状态，不能将未完成结果标记成功。
- 启动命令、实际容器 ID 保存在 `../gse_baseline/runs/gse_baseline_urgent/eval_queue_containers_20261126.json`。父推理容器 ID 登记在计划和阶段状态中。

2026-11-26 18:54 更新：Metis 两个分片均正常退出（exit=0），1023/1023 条推理完成。为并行评测，停止了仅处于等待状态的原质量容器 `a852a8d83073`；Metis 质量评测移至空闲物理 NPU7，容器 `32314877a4fa`，仍用质量评测镜像、UTMOS batch=1、NISQA batch=8，学习率/warmup/条件丢弃/CFG 均不适用。计划为 `../gse_baseline/runs/gse_baseline_urgent/metis_eval_plan_npu7_20261126.json`，启动记录为 `../gse_baseline/runs/gse_baseline_urgent/metis_quality_container_npu7_20261126.json`。BSRNN ASR 保持运行，原 ASR 容器 `ff929fe6ff93` 会在其完成后继续 Metis ASR；两个模型的指标口径和输出目录不变。

2026-11-26 20:26 更新：BSRNN OWSM 已完成 1023/1023；质量与 ASR 结果已写入 `corrected_full_npu7/metrics_summary.json`。Metis 质量评测已完成，OWSM ASR 仍在物理 NPU4 运行，当前转录缓存约 324/1023，最终 CAcc/WER/CER 尚未生成。

2026-11-27 09:57 更新：三套模型均已完成相同的 1023 条 URGENT nonblind 输入、DNSMOS/UTMOS/NISQA 和 OWSM WER/CER/CAcc 评测。Metis 最终 CAcc/WER/CER=`0.7514/0.4030/0.2486`；所有阶段状态均为 `complete`，汇总文件为各输出目录的 `metrics_summary.json` 和 `wandb_evaluation_metrics.json`。旧 BSRNN 错误复数先验版本未纳入结果。

2026-11-27 10:06 归档整理：三套模型的推理、评测、状态和计划目录已从仓库外层 `runs/gse_baseline/` 移入 `gse_baseline/runs/gse_baseline_urgent/`；原外层目录已移除。三套正式输出仍分别为 `bsrnn_flow_urgent2026/`、`gap_urgenet_urgent2026/`、`metis_se_urgent2026/`，共计 1023 条音频和完整指标文件均已复核。

Metis 使用 `/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/metis_se_infer`；Ascend Docker 中把该环境 site-packages 放在全局 CANN Python 路径之前，并添加 Triton 3.8 与 torch-npu 2.6 的 `AttrsDescriptor` 兼容 shim。加载包含共享 `istft.window` 的官方 safetensors 时使用 `load_state_dict`，避免 safetensors 的别名保存检查错误。

## 环境与运行目录

环境规格文件：

- `gse_baseline/environments/metis_se_infer.yml`
- `gse_baseline/environments/bsrnn_flow_infer.yml`
- `gse_baseline/environments/gap_urgenet_infer.yml`

三个 conda 环境目录均存在：`/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/metis_se_infer`、`/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/bsrnn_flow_infer`、`/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/gap_urgenet_infer`。本次 BSRNN/GAP 正式 NPU 推理使用已验证的 Ascend Docker Python；Metis 使用容器中的上述专用 conda Python。

目标输出目录：

- `../gse_baseline/runs/gse_baseline_urgent/metis_se_urgent2026/`
- `../gse_baseline/runs/gse_baseline_urgent/bsrnn_flow_urgent2026/`
- `../gse_baseline/runs/gse_baseline_urgent/gap_urgenet_urgent2026/`

适配边界：

- GAP 修复官方单窗口 NumPy/Tensor 二次转换和短音频空 patch 两个切分 bug；仍使用官方 8 秒窗口、4 秒 hop。
- BSRNN 修复官方 `Y.cuda()` 硬编码；checkpoint 先在 CPU 反序列化再搬到 NPU。
- CANN 8.2 不支持 ESPnet STFT 复数 `abs`，BSRNN 的 STFT/逆 STFT 仅在该频谱边界 CPU 回退，flow/BSRNN 主干和采样器保持 NPU。复数先验噪声改为两个实部随机张量构造。
- GAP 运行日志出现 `aten::unfold_backward` NPU CPU fallback 警告；模型仍完成推理，需在全量完成后统计其实际影响。

已完成 GAP、BSRNN 的单条 CPU/NPU 对照和 Metis NPU smoke；全量完成后统一汇总 DNSMOS SIG/BAK/OVRL/P.808、UTMOS、NISQA、WER/CER/CAcc。Metis 未做完的 CPU 对照不能写成已验证。
