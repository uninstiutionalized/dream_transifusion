# Model Download and Path Setup

训练需要三类外部权重：

- Dream-7B: `Dream-org/Dream-v0-Base-7B`
- WavLM: `microsoft/wavlm-base-plus`
- WavTokenizer: `novateur/WavTokenizer-large-speech-75token` 的 `wavtokenizer_large_speech_320_v2.ckpt`

本机默认统一放在：

```text
/home/qh/WorkPlace/qh/1_CKPT/
```

## Current Local Status

我在这台机器上看到：

```text
/home/qh/WorkPlace/qh/1_CKPT/models/Dream-v0-Base-7B/
  config/tokenizer/custom code 已有
  缺少实际 *.safetensors shard

/home/qh/WorkPlace/qh/1_CKPT/models/wavlm-base-plus/
  config/preprocessor_config 已有
  缺少 pytorch_model.bin 或 model.safetensors

/home/qh/WorkPlace/qh/1_CKPT/WavTokenizer-large-speech-75token/
  wavtokenizer_large_speech_320_v2.ckpt 已有
```

所以当前最需要补的是 Dream 和 WavLM 的模型权重文件。

## One Command

```bash
cd /home/qh/WorkPlace/Dream-GSR
bash scripts/download_models.sh
```

如果直连 Hugging Face 很慢，可以显式指定镜像：

```bash
cd /home/qh/WorkPlace/Dream-GSR
HF_ENDPOINT=https://hf-mirror.com bash scripts/download_models.sh
```

脚本默认设置：

```bash
HF_HUB_DISABLE_XET=1
HF_HUB_DOWNLOAD_TIMEOUT=60
HF_HOME=/home/qh/WorkPlace/qh/hf_cache
```

如果 `hf` 命令不存在，先装工具：

```bash
pip install -U huggingface_hub
```

如果模型仓库需要权限，先登录：

```bash
hf auth login
```

## Expected Paths

`configs/train_local.yaml` 默认读取：

```yaml
dream_path: /home/qh/WorkPlace/qh/1_CKPT/models/Dream-v0-Base-7B
wavlm_path: /home/qh/WorkPlace/qh/1_CKPT/models/wavlm-base-plus
wavtokenizer_config: /home/qh/WorkPlace/Dream-GSR/third_party/wavtokenizer/configs/wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml
wavtokenizer_ckpt: /home/qh/WorkPlace/qh/1_CKPT/WavTokenizer-large-speech-75token/wavtokenizer_large_speech_320_v2.ckpt
```

运行前可以快速检查：

```bash
test -f /home/qh/WorkPlace/qh/1_CKPT/models/Dream-v0-Base-7B/model.safetensors.index.json && echo "Dream metadata OK"
find /home/qh/WorkPlace/qh/1_CKPT/models/Dream-v0-Base-7B -maxdepth 1 -name '*.safetensors' | head
find /home/qh/WorkPlace/qh/1_CKPT/models/wavlm-base-plus -maxdepth 1 \( -name '*.safetensors' -o -name 'pytorch_model*.bin' \) | head
test -f /home/qh/WorkPlace/qh/1_CKPT/WavTokenizer-large-speech-75token/wavtokenizer_large_speech_320_v2.ckpt && echo "WavTokenizer OK"
```

## Manual Downloads

Dream:

```bash
hf download Dream-org/Dream-v0-Base-7B \
  --local-dir /home/qh/WorkPlace/qh/1_CKPT/models/Dream-v0-Base-7B
```

WavLM:

```bash
hf download microsoft/wavlm-base-plus \
  --local-dir /home/qh/WorkPlace/qh/1_CKPT/models/wavlm-base-plus
```

WavTokenizer:

```bash
hf download novateur/WavTokenizer-large-speech-75token \
  wavtokenizer_large_speech_320_v2.ckpt \
  --local-dir /home/qh/WorkPlace/qh/1_CKPT/WavTokenizer-large-speech-75token
```

## Training Override

不改配置文件也可以临时覆盖路径：

```bash
cd /home/qh/WorkPlace/Dream-GSR
DREAM_PATH=/your/path/Dream-v0-Base-7B \
WAVLM_PATH=/your/path/wavlm-base-plus \
WAVTOKENIZER_CKPT=/your/path/wavtokenizer_large_speech_320_v2.ckpt \
bash scripts/train.sh
```
