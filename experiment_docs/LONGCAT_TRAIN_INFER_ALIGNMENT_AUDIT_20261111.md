# LongCat semantic CFM 训练 / 推理一致性排查

> 2026-11-11 后续：已按用户指令删除下列旧 CFM 训练及两路推理结果；路径仅用于历史追溯。
> 原配置、指标和元数据已归档至[删除清单](LONGCAT_INVALID_CFM_CLEANUP_20261111.json)。
> 训练前端与 GT 推理已修正为官方 ×32767，并增加显式配置检查；本页“未修改生产前端”
> 等表述描述的是修复之前的诊断阶段。新任务见[官方幅度重训](CFM_LONGCAT_OFFICIAL_22X1024_10S_20K40K_20261111.md)。

## 结论

确认一个严重的接入约定不一致：CFM 训练前端及 GT-token 推理直接调用底层
`WavToLabel`，传入约 [-1, 1] 的波形；官方 LongCat wrapper 和 Dream 的训练目标
调用路径会先乘 32767。两条支路的 token 帧数相同，但 token 内容明显不同。
当前 Dream + CFM 不是正确对齐的 LongCat 端到端实验，不能据此评价 tokenizer 优劣。

GT-token 路径与 CFM 都漏缩放，因此两者彼此一致，却偏离官方 tokenizer 定义。
这说明 Dream/CFM 条件不一致不能单独解释 GT 路径 WER 0.502778；还需要用正确
token 条件训练 CFM 并重新评测，才能确定剩余性能差距。不能仅给旧模型的推理
输入加乘法就称已修复：这会改变旧 CFM checkpoint 接收到的条件分布。

## 实验与路径

- 数据：URGENT 2026 nonblind 1023 条。
- noisy：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
- clean：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean/0`。
- CFM：`runs/cfm_emilia_longcat_semantic_20k40k_8npu_20261104/model_60000.pt`，
  同目录 `resolved_config.yaml`，22 层、10s、20k＋40k。
- Dream：`runs/train_longcat_semantic_dlm_stage1_8npu_dataequiv_20261110/checkpoint_step_00037500.pt`。
- GT-token 输出：`runs/inference_urgent26_nonblind_longcatgt_longcat_cfm60k_20261111`。
- Dream 输出：`runs/inference_urgent26_nonblind_dream_longcat_cfm60k_20261111_retry`。
- 两路均 CFM Euler 8 步、CFG 0.5、null=`token_and_noisy`、sway=-1、10s/1s overlap；Dream 2 步。
- GT 指标：上述 GT 输出的 `eval_ascend/urgent2026/urgent2026_metrics.json`：
  WER 0.5027784209、CER 0.3255828843、CAcc 0.6744171157，1023 条。
- 本次诊断结果：`runs/longcat_alignment_audit_20261111/audit.json` 和 `mel_audit.json`。

## Token 输入幅度测试

官方代码 `LongCat-Audio-Codec/networks/semantic_codec/LongCatAudioCodec_model.py`
的 `get_semantic_codes[_with_lengths]` 显式使用 `audio_data.squeeze(1) * 32767`。
Dream 的 `enhance_dream/longcat_semantic_target.py` 调用此接口。
`enhance_cfm/longcat_frontend.py` 及 `scripts/infer_longcat_cfm.py` 直接调用底层
tokenizer，没有做缩放；本次 GT 推理快照与当前 CFM 前端逐字节一致。

固定同一音频、权重、设备，只改变输入缩放：

| 样本 | 截取上限 | 实际 token 数 | 原始幅度与官方幅度的 token 相同比例 |
| --- | ---: | ---: | ---: |
| fileid_1 | 2s | 33 | 21.21% |
| fileid_1 | 10s（实际约 6.89s） | 115 | 33.04% |
| fileid_1001 | 10s | 167 | 85.03% |
| fileid_101 | 10s（实际约 4.44s） | 74 | 28.38% |

四例按 token 加权相同比例 53.47%，仅是本次样本统计，不代表全测试集。
三条完整/首个 chunk 重算的未缩放 token 与已有 GT 推理 manifest **100% 一致**，
证明已保存的 GT 结果确实使用了此约定。

## 帧数、重采样与补齐

- 10s：16 kHz 输入 160,000 samples → 998 Fbank frames → 167 semantic tokens；
  24 kHz / hop256 的 BigVGAN Mel 为 937 帧，二者帧率不同本身不是错误。
- 上述各例 direct→16k 与训练 direct→24k→16k 的未缩放 token 全部一致。
- 补齐到 960 samples 的整数倍后，两种缩放各自的有效 token 全部不变。
- 2s 样本补齐至 10s、保留 valid length，两种缩放各自的有效 token 全部不变。
- 全部 1023 条 clean 与 noisy 时长匹配。现有 GT 输出与原输入换算至24k的时长
  有275条存在1–2采样点差，最大2采样点（约0.083ms），不是整帧漂移。
- SenSE 训练和推理的 `backbones/dit.py` 文件逐字节一致；`TextEmbedding`
  把 token 放在序列前部，其余 padding，不做按帧率插值或重复。实测167 tokens
  在937帧中仅前167位置非零，S3的500 tokens则前500位置非零。
  这是两路共同的文本式条件设计，Transformer仍可跨位置读取，并非已确认的
  训练/推理错位；是否增加显式时间对齐需要独立训练消融，不能只改推理。

## Mel 和 NPU 数值检查

- 三条音频的训练 `_bigvgan_mel_batch` 与推理 `MelSpec`：形状相同、数值最大误差 **0**。
- 混合长短音频 batch 与单条推理的有效 Mel 最大误差9.54e-7，见 `mel_audit.json`。
- Mel CPU/NPU 最大误差不超过约7.2e-4。
- 2s 样本 LongCat Fbank/CMVN CPU/NPU 最大误差约6.34e-4；完整 tokenizer
  未缩放33/33 token相同，官方缩放32/33相同；这一例存在1个量化标签差异，
  尚无大范围数值损坏证据，不能将其外推为所有长度完全一致。
- LongCat preemphasis 的 replicate pad 在 [1,198,400]、[1,998,400]、
  [2,998,400] 三个形状与CPU完全一致。
- 两次推理保存的 BigVGAN filter 源码均包含已验证的 `index_select` padding 修复。
  本次未重新执行完整声码器 CPU/NPU 对比，历史验证见
  [BigVGAN 排查](bigvgan_codeswitch_cpu_npu_20261104.md)。

## 诊断任务

均为只读检查，无训练、无 CFM 采样，学习率 / warmup / 条件丢弃 / CFG 强度均不适用。

| Parent job | 资源 | 检查 | 脚本 |
| --- | --- | --- | --- |
| `job-179437861912961009141-chenguanyu` | 单 task、1 NPU、8 CPU、64G，节点0008；Completed | 官方 encoder 权重、batch1；幅度、token、CPU/NPU、padding | `scripts/audit_longcat_alignment.py` |
| `job-179437884419105467484-chenguanyu` | 单 task、1 NPU、8 CPU、32G，节点0008；Completed | 无权重、batch1/2；Mel和条件位置 | `scripts/audit_longcat_mel.py` |

镜像均为 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`，
单卡，未停止或修改正在运行的正式训练。本轮未修改生产前端或历史 checkpoint。

后续应新增显式输入幅度约定的配置，使用官方 token 定义训练新 CFM；保留旧模型的
legacy 约定以便复现。再用同一 CFM 比较官方 clean GT tokens 和 Dream预测tokens。
与 S3 的公平对照还应使用相同22层/10s/数据/预算；历史28层/30s结果有额外混杂因素。
