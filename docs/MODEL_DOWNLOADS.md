# Model Paths

本机权重统一入口：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints`。
现有权重通过软链接访问，原文件仍保留在代码目录中，无需重复复制大文件。

| 权重 | checkpoint 目录下的路径 |
| --- | --- |
| Dream-v0-Instruct-7B | `models/Dream-v0-Instruct-7B` |
| WavLM Large | `WavLM-Large.pt` |
| Whisper large-v3 | `whisper/large-v3.pt` |
| WavTokenizer Large | `WavTokenizer-large-speech-75token/wavtokenizer_large_speech_320_v2.ckpt` |
| S3Tokenizer v1 ONNX | `s3tokenizer/speech_tokenizer_v1.onnx` |
| SenSE CFM | `SenSE/SenSE_Base/SenSE_CFM.safetensors` |
| BigVGAN | `bigvgan_v2_24khz_100band_256x` |
| OWSM / RawNet3 | `espnet/owsm_v3.1_ebf` / `espnet/voxcelebs12_rawnet3` |
| DNSMOS / NISQA | `audio_metrics/DNSMOS` / `audio_metrics/NISQA` |

代码来源是 `CGY_WORK/code/dream-gsr`、`CGY_WORK/code/gse_baseline/SenSE`、
`CGY_WORK/code/gse_baseline/unipase` 和
`CGY_WORK/code/AudioFeatExtraction`。模型架构 YAML 与 Python 源码仍属于代码目录，
不能用 checkpoint 文件替代。HF 模型 ID（例如 `Dream-org/Dream-v0-Instruct-7B`）
是远端仓库标识，不是旧服务器路径。

## Verification

```bash
CKPT_ROOT=/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints
test -f "$CKPT_ROOT/models/Dream-v0-Instruct-7B/model.safetensors.index.json"
test -f "$CKPT_ROOT/WavLM-Large.pt"
test -f "$CKPT_ROOT/whisper/large-v3.pt"
test -f "$CKPT_ROOT/WavTokenizer-large-speech-75token/wavtokenizer_large_speech_320_v2.ckpt"
test -f "$CKPT_ROOT/SenSE/SenSE_Base/SenSE_CFM.safetensors"
test -f "$CKPT_ROOT/s3tokenizer/speech_tokenizer_v1.onnx"
test -f "$CKPT_ROOT/bigvgan_v2_24khz_100band_256x/bigvgan_generator.pt"
```

`configs/train_base.yaml` 使用 Instruct-7B、WavLM-Large 和 Large WavTokenizer；
Whisper 变体使用 `checkpoints/whisper/large-v3.pt`。
历史 backup 配置中的 Base-7B、WavLM-base-plus、Small WavTokenizer 尚无本地权重，
迁移时只改路径，不自动换成不同模型。

数据缺失项与路径迁移的备份方式见 [LOCAL_PATHS.md](LOCAL_PATHS.md)。
