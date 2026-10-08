# Variable-length training

默认训练仍是**固定秒数裁剪**（`seconds`，例如 3s）。打开变长后：短句保留全文并在 batch 内 pad；长句按 `seconds` **截断**；loss / mask / attention 只在真实有效长度上计算。

WavTokenizer 与 S3 (`audio_backend: s3_sense`) 都支持。可选手动加 `--length-bucketing` 减 pad 浪费。

## 怎么开

### 方式 A：现成配置（S3 变长 + 分桶 + packet loss，推荐）

```bash
python train.py --config configs/train_varlen_s3_sense_packet.yaml
```

相对固定长 S3 基线 `configs/train_s3_sense.yaml`，该 config 额外打开：

| 项 | 固定长 S3 | 变长 S3（本 config） |
| --- | --- | --- |
| `variable_length` | false | **true**（max 10s） |
| `length_bucketing` | false | **true**（边界 `[3, 6, 10]`） |
| `batch_size` / `grad_accum_steps` | 12 / 1 | **4 / 2** |
| `snr_min` / `snr_max` | 5 / 25 | **-5 / 25** |
| `packet_loss_prob` | 0 | **0.10** |
| `run_name` | `..._lora_24k` | `..._varlen_packet_lora_24k` |

多卡：

```bash
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes 2 train.py \
  --config configs/train_varlen_s3_sense_packet.yaml
```

### 方式 B：CLI 开关

```bash
python train.py --config configs/train_s3_sense.yaml \
  --variable-length --length-bucketing --batch-size 2 \
  --snr-min -5 --snr-max 25 --packet-loss-prob 0.1

# WavTokenizer 变长（可再加 --length-bucketing）
python train.py --config configs/train_en75_mls25.yaml --variable-length --batch-size 2
```

## Length bucketing

依赖已扫好的 `configs/duration_index/<source>.durations.json`（见下）。每个 batch 先抽一个时长桶，再只在该桶内按 source 权重采样。

```yaml
variable_length: true
seconds: 10.0
length_bucketing: true
length_bucket_boundaries_sec: [3, 6, 10]
duration_index_dir: configs/duration_index
```

桶：`[0,3), [3,6), [6,10]`（`>10s` 截断后进顶桶）。

## Super-resolution 门控

`lowpass` / `downsample` **仅当** `original_sample_rate >=` 训练采样率（24 kHz）时才会被选中。  
16 kHz MLS 等先上采样到 24 kHz 的样本不再做假超分；LibriTTS 24k / VCTK 48k 仍可。其它退化不受影响。

## Duration index

脚本：`scripts/scan_utterance_durations.py`  
目录：`configs/duration_index/`（en75_mls25 已扫完：约 215 万条）

```bash
docker run --rm -w /aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr \
  docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-dream-gsr:v1.0 \
  python scripts/scan_utterance_durations.py \
    --data-config configs/data/en75_mls25.yaml --workers 32
```

## 注意

1. **`seconds` 语义**：变长时是最大秒数。
2. **显存**：降 `batch_size`；OOM 先减 batch / `seconds`。
3. **新 run**：不要覆盖正在跑的固定长 S3 目录。
4. **测试**：`pytest tests/test_variable_length.py tests/test_length_buckets.py tests/test_audio_degrader.py`

## 行为摘要

- Dataset：`pad_crop(..., variable_length=True)`；分桶时 `__getitem__(bucket_id)`
- Collator：pad + `valid_lengths`；并把 `original_sample_rate` 传给 degrader
- Backend：`encode_wav_with_lengths` → `code_lengths`
- 条件 / mask / attention：忽略 padding

相关代码：`train.py`、`online_degrade_pairs/length_buckets.py`、`audio_degrader.py`、`enhance_dream/`。
