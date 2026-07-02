# Model download and path setup

本项目训练时需要三类外部模型/权重：

- Dream-7B: `Dream-org/Dream-v0-Base-7B`
- WavLM: `microsoft/wavlm-base-plus`
- WavTokenizer: 本仓库已有代码在 `third_party/wavtokenizer/`，还需要单独下载 `.ckpt` 权重

推荐把大模型统一放在 `/root/1_CKPT/`，因为当前 `scripts/train.sh` 默认就是按这个目录找模型。

## 1. 准备下载工具

```bash
pip install -U huggingface_hub hf_transfer
git lfs install
```

如果网络允许，可以打开 Hugging Face 的加速下载：

```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
```

如果模型仓库需要登录，先执行：

```bash
huggingface-cli login
```

## 2. 创建模型目录

```bash
mkdir -p /root/1_CKPT/models
mkdir -p /root/1_CKPT/audio_codecs/wavtokenizer
```

## 3. 下载 Dream-7B

```bash
huggingface-cli download Dream-org/Dream-v0-Base-7B \
  --local-dir /root/1_CKPT/models/Dream-v0-Base-7B \
  --local-dir-use-symlinks False
```

下载完成后，目录应类似：

```text
/root/1_CKPT/models/Dream-v0-Base-7B/
  config.json
  tokenizer_config.json
  *.safetensors
  ...
```

代码中使用位置：

- `scripts/train.sh` 里的 `DREAM_PATH`
- `train.py` 参数 `--dream-path`
- `enhance_dream/dream_audio_adapter.py` 里通过 `AutoTokenizer.from_pretrained(dream_path)` 和 `AutoModel.from_pretrained(dream_path)` 加载

## 4. 下载 WavLM

```bash
huggingface-cli download microsoft/wavlm-base-plus \
  --local-dir /root/1_CKPT/models/wavlm-base-plus \
  --local-dir-use-symlinks False
```

下载完成后，目录应类似：

```text
/root/1_CKPT/models/wavlm-base-plus/
  config.json
  preprocessor_config.json
  pytorch_model.bin 或 model.safetensors
  ...
```

代码中使用位置：

- `scripts/train.sh` 里的 `WAVLM_PATH`
- `train.py` 参数 `--wavlm-path`
- `enhance_dream/condition_encoder.py` 里通过 `WavLMModel.from_pretrained(wavlm_path)` 加载

如果你不想提前下载 WavLM，也可以把 `WAVLM_PATH` 保持为 `microsoft/wavlm-base-plus`，运行时会走 Hugging Face 缓存；但训练机器离线或网络不稳定时，建议下载到本地目录。

## 5. 下载 WavTokenizer 权重

本仓库已经带了 WavTokenizer 代码：

```text
third_party/wavtokenizer/
```

训练脚本默认使用 24 kHz / 75 token-per-second 的 config：

```text
third_party/wavtokenizer/configs/wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml
```

只需要下载对应 ckpt：

```bash
huggingface-cli download novateur/WavTokenizer \
  WavTokenizer_small_320_24k_4096.ckpt \
  --local-dir /root/1_CKPT/audio_codecs/wavtokenizer \
  --local-dir-use-symlinks False
```

下载完成后应存在：

```text
/root/1_CKPT/audio_codecs/wavtokenizer/WavTokenizer_small_320_24k_4096.ckpt
```

代码中使用位置：

- `scripts/train.sh` 里的 `WAVTOKENIZER_CONFIG`
- `scripts/train.sh` 里的 `WAVTOKENIZER_CKPT`
- `train.py` 参数 `--wavtokenizer-config` 和 `--wavtokenizer-ckpt`
- `enhance_dream/wavtokenizer_codec.py` 里通过 `WavTokenizer.from_pretrained0802(config_path, ckpt_path)` 加载

注意：当前默认脚本用的是 `frame75` config，但 ckpt 文件名是 `small_320_24k_4096`。这里先保持项目原本默认配置。如果后续确认要换成 40 Hz / 40 token-per-second 模型，需要同时改 `WAVTOKENIZER_CONFIG` 和 `WAVTOKENIZER_CKPT`，不要只换其中一个。

## 6. 需要改哪里的路径

最推荐只改一个文件：

```text
scripts/train.sh
```

对应位置在文件开头：

```bash
WAVTOKENIZER_CONFIG=${WAVTOKENIZER_CONFIG:-"${PROJECT_ROOT}/third_party/wavtokenizer/configs/wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml"}
WAVTOKENIZER_CKPT=${WAVTOKENIZER_CKPT:-"/root/1_CKPT/audio_codecs/wavtokenizer/WavTokenizer_small_320_24k_4096.ckpt"}
DREAM_PATH=${DREAM_PATH:-"/root/1_CKPT/models/Dream-v0-Base-7B"}
WAVLM_PATH=${WAVLM_PATH:-"/root/1_CKPT/models/wavlm-base-plus"}
```

如果你按上面的推荐目录下载，就不用改路径；直接运行训练脚本即可。

如果你把模型下载到了别的地方，有两种改法。

方式 A：运行时覆盖环境变量，不改代码：

```bash
cd /root/Dream_GSR

DREAM_PATH=/your/path/Dream-v0-Base-7B \
WAVLM_PATH=/your/path/wavlm-base-plus \
WAVTOKENIZER_CKPT=/your/path/WavTokenizer_small_320_24k_4096.ckpt \
bash scripts/train.sh
```

方式 B：直接修改 `scripts/train.sh` 里的默认值：

```bash
DREAM_PATH=${DREAM_PATH:-"/your/path/Dream-v0-Base-7B"}
WAVLM_PATH=${WAVLM_PATH:-"/your/path/wavlm-base-plus"}
WAVTOKENIZER_CKPT=${WAVTOKENIZER_CKPT:-"/your/path/WavTokenizer_small_320_24k_4096.ckpt"}
```

一般不需要改 Python 文件。Python 文件已经通过命令行参数接收路径，训练脚本负责把路径传进去。

## 7. 快速检查路径是否存在

```bash
test -d /root/1_CKPT/models/Dream-v0-Base-7B && echo "Dream OK"
test -d /root/1_CKPT/models/wavlm-base-plus && echo "WavLM OK"
test -f /root/1_CKPT/audio_codecs/wavtokenizer/WavTokenizer_small_320_24k_4096.ckpt && echo "WavTokenizer ckpt OK"
test -f /root/Dream_GSR/third_party/wavtokenizer/configs/wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml && echo "WavTokenizer config OK"
```

## 8. 相关来源

- Dream-7B: https://huggingface.co/Dream-org/Dream-v0-Base-7B
- WavLM Base Plus: https://huggingface.co/microsoft/wavlm-base-plus
- WavTokenizer: https://huggingface.co/novateur/WavTokenizer
- WavTokenizer code: https://github.com/jishengpeng/WavTokenizer
