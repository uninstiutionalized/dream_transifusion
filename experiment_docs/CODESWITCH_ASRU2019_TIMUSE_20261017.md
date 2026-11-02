# ASRU-2019 CodeSwitch · TIMUSE Dream-GSR

## 目的

验证当前 OWSM ASR 在中英文混合语音上的结果，并比较：原始音频、原始音频经过 Dream-GSR、Stage 2 退化后经过 Dream-GSR。

本次按用户要求固定抽取 1,000 条，不跑完整 16,152 条测试集。

## 数据与清单

- 数据根目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/bench/ASRU2019_CodeSwitching`
- 参考文本：`ASRU_test-text.txt`
- 采样：seed `20261017`，按英文词数量分层后比例抽样
- 选中数量：1,000
- 分层数量：`en_1=653`、`en_2=328`、`en_3=16`、`en_4plus=3`
- ASR 语言提示：所有样本固定为 `zho`，beam size `5`
- 清单和选择记录：`runs/codeswitch_asru2019_timuse/manifests/`

## Stage 2 退化

退化使用与 TIMUSE Stage 2 训练相同的配置和资源池：

- 配置：`configs/degradation/v2_stage2_hard_16k.yaml`
- 训练 run 配置：`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/config.json`
- 退化 seed：`42`；每个 utterance 使用稳定 `sample_key`
- 噪声文件：136,092；RIR 文件：60,248
- 输出：`runs/codeswitch_asru2019_timuse/degraded/wav/`
- 逐条元数据：`runs/codeswitch_asru2019_timuse/degraded/degradation.jsonl`

原始、退化音频均为 16 kHz 单声道；退化输出 1,000/1,000 可读。

## Dream-GSR 推理

- 推理镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`（已核对历史 VC 提交命令）。
- 基础配置：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/config.json`。
- 启动脚本：[run_codeswitch_gsr_4npu.sh](../scripts/run_codeswitch_gsr_4npu.sh)。配置里的默认 CFM 权重被命令行覆盖，实际使用下列 9k 权重。
- Dream checkpoint：`runs/train_s3_sense_16k_whisper_layerweighted_lora64_stage2/checkpoint_step_00150000.pt`
- SenSE CFM checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/SenSE/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors`
- Dream masked decode：2 步
- CFM NFE：8
- `cfg_strength=0.5`
- CFG null mode：`token_only`（丢弃 S3 条件，保留 noisy Mel 条件）
- chunk：最多 10 秒；overlap 1 秒
- 输出：
  - raw → GSR：`runs/codeswitch_asru2019_timuse/gsr_clean/`
  - Stage 2 → GSR：`runs/codeswitch_asru2019_timuse/gsr_degraded/`

两组均处理 1,000/1,000，`failed=0`。四卡任务分别为：

- clean：`job-179223981877362008183-chenguanyu`
- Stage 2：`job-179223952437726993125-chenguanyu`

## OWSM ASR

镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-espnet-cann8.2`，单机 4 NPU，模型：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/espnet/owsm_v3.1_ebf`。

结果目录：

- raw：`runs/codeswitch_asru2019_timuse/raw_asr/`
- GSR-clean：`runs/codeswitch_asru2019_timuse/gsr_clean_asr/`
- GSR-stage2：`runs/codeswitch_asru2019_timuse/gsr_degraded_asr/`

任务均完成 1,000/1,000：

- raw：`job-179224104207073240179-chenguanyu`
- GSR-clean：`job-179224104179733837477-chenguanyu`
- GSR-stage2：`job-179224104187010889226-chenguanyu`

ESPnet 日志提示 CUDA-only `flash_attn` 未安装并回退默认 attention；这是昇腾 ESPnet 镜像的预期配置，模型仍使用 `--device npu`。

## 结果

官方 URGENT 指标和 CodeSwitch 专项指标均保存在 `codeswitch_metrics.json`；总对比保存在 `runs/codeswitch_asru2019_timuse/codeswitch_comparison.json`。

| 输入 | 官方 WER | 官方 CER | 官方 CAcc | mixed CER | mixed token WER | 中文 CER | 英文词 WER | 英文整句准确率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0.9993 | 0.6292 | 0.3708 | 0.4027 | 0.2968 | 0.3087 | 0.9796 | 0.0070 |
| Raw → GSR | 0.9996 | 0.6357 | 0.3643 | 0.4142 | 0.3110 | 0.3266 | 0.9920 | 0.0060 |
| Stage 2 → GSR | 0.9995 | 0.6738 | 0.3262 | 0.4767 | 0.3906 | 0.4189 | 0.9956 | 0.0050 |

这些结果显示，当前 OWSM 的 `zho` 提示下，英文词几乎都被转写为中文音译或错误字符；GSR 在本次 clean 输入上没有改善 CodeSwitch 识别，Stage 2 退化后整体进一步下降。该结论只针对当前 1,000 条、Dream 2 步、官方 CFM 8 NFE 和 `zho` prompt 配置。

## Qwen3-ASR 对照

随后使用已有的国内 ModelScope 下载（实际目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/llm/qwen/Qwen3-ASR-1.7B`；指定路径 `/aistor/sjtu/hpc_stor01/home/chenguanyu/llm/Qwen3-ASR-1.7B` 为其映射）重新识别同一批音频。Qwen3-ASR 使用 Transformers 后端、Ascend NPU、自动语言识别，不强制 `zho`。

本轮 Qwen ASR 使用 `hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6` 镜像，
通过用户目录 `/aistor/sjtu/hpc_stor01/home/chenguanyu/.local/lib/python3.10/site-packages` 加载 Qwen ASR 依赖。
参数为 BF16、`max_inference_batch_size=1`、`max_new_tokens=256`、4 个分片。
启动入口：[run_qwen_asr_codeswitch_4npu.sh](../scripts/run_qwen_asr_codeswitch_4npu.sh)。
历史作业均已 Completed：Raw `job-179224311817360785818-chenguanyu`，
GSR-clean `job-179224311814184121557-chenguanyu`，Stage2 `job-179224311814184810576-chenguanyu`。

| 输入 | 官方 WER | 官方 CER | 官方 CAcc | mixed CER | mixed token WER | 中文 CER | 英文词 WER | 英文整句准确率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw → Qwen3-ASR | 0.9548 | 0.3981 | 0.6019 | 0.0562 | 0.0506 | 0.0346 | 0.2480 | 0.736 |
| Raw → GSR → Qwen3-ASR | 0.9499 | 0.4002 | 0.5998 | 0.0628 | 0.0572 | 0.0407 | 0.2626 | 0.725 |
| Stage 2 → GSR → Qwen3-ASR | 0.9543 | 0.4549 | 0.5451 | 0.1672 | 0.1485 | 0.1373 | 0.4464 | 0.577 |

Qwen3-ASR 明显保留了英文词，验证了前一轮 OWSM 结果主要受 ASR 后端/语言提示影响。Qwen 结果目录为 `runs/codeswitch_asru2019_timuse/qwen_raw_asr/`、`qwen_gsr_clean_asr/` 和 `qwen_gsr_stage2_asr/`，汇总为 `runs/codeswitch_asru2019_timuse/qwen_codeswitch_comparison.json`。
