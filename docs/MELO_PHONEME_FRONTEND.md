# G2P：MeloTTS 多语种音素条件

当前实现复用 [MeloTTS](https://github.com/myshell-ai/MeloTTS) 的语言前端和
phone/tone/language 编码，将转录变成原 SenSE CFM 可接收的 512 维条件；
声学条件仍为 noisy Mel。模型方案统一名为 **G2P**，已接入 `enhance_cfm.train`
的两阶段训练、EMA、CFG和固定验证队列。最新容器数据准备及8卡训练状态见
[正式运行记录](../experiment_docs/G2P_PREFIXPAD_TRAINING_20261203.md)。

前端策略为 [g2p.yaml](../configs/phonemes/g2p.yaml)，完整训练配置为
[g2p_22x1024_10s_20k40k_8npu.yaml](../configs/sense_cfm_ascend/g2p_22x1024_10s_20k40k_8npu.yaml)。
数据准备及启动命令见[G2P 训练说明](G2P_CFM_TRAINING.md)。早期 `frontend.yaml` 已删除。
核验数据和结果见[实验记录](../experiment_docs/MELO_PHONEME_FRONTEND_20261203.md)。

## 上游与语言覆盖

固定上游 revision：`209145371cff8fc3bd60d7be902ea69cbdb7965a`。
官方源文件原样保存在资产目录 `upstream/melo/text/`，许可证在 `upstream/LICENSE`。
原始归档、各源文件及 tokenizer 字典的校验值在 `sources.json` 和
[tokenizer lock](../configs/phonemes/melo_tokenizers.lock.json) 中；安装不接受不同的本地 lock 覆盖仓库版本。

| 语言 | 当前前端 | 约定 |
|---|---|---|
| 中 | Melo `chinese_mix` | 官方中英混合前端；`ZH_MIX_EN` |
| 英 | Melo `english` | 词典/G2P，保留英文重音 |
| 日 | Melo `japanese` | 日语分词、读音及上游声调约定 |
| 韩 | Melo `korean` | 韩语 G2P/音变及上游符号 |
| 法 | Melo `french` | 上游法语 normalizer/phonemizer |
| 西 | Melo `spanish` | 上游西语 normalizer/phonemizer |
| 德 | eSpeak NG 扩展 | 不是 Melo 官方德语前端；使用 IPA 字符并追加必要符号 |

Melo 官方发布的是六语种的各语言模型，并非一个覆盖所有语言的统一 checkpoint。
这里沿用的是共用的前端与 ID 体系，不加载其 TTS 或 BERT 权重。
通过离线 tokenizer 字典保留上游分词和 `word2ph` 行为；`word2ph` 是文本 token
与音素的计数关系，**不是音素与音频帧的时间对齐**。

语言由数据标注选择。只明确支持上游的中英混合规则；没有沿用早期自定义前端的
任意拉丁语种混语检测，也没有保证所有借词按原语种发音。不支持的文字系统、
tokenizer UNK、词表外音素和纯静音文本会被拒绝并记录。其余文本规范化沿用上游，
包括标点/数字处理，不能把转换成功等同于发音正确或逐字符保留。

## 编码与 CFM 接口

固定词表：[melo_symbols.json](../configs/phonemes/melo_symbols.json)。

- 231 个 phone ID：保留上游 219 个符号原编号，末尾追加 12 个德语所需符号。
- 16 个 tone ID：沿用上游声调/重音偏移；当前德语使用 14。
- 8 个 language ID：ZH=0、JP=1、EN=2、ZH_MIX_EN=3、KR=4、ES/SP=5、FR=6、DE=7。
- `_` 的 phone ID 为 0，也是实际边界符；padding 由显式长度判断，不能按 ID 0 删除。
- 不插入 VITS 的间隔 blank，不提取 BERT embedding；这两项是面向 CFM 的适配选择。

每条记录保留 `text`、`normalized_text`、`language`、`melo_language`、`phones`、
`local_tones`、`phone_ids`、`tone_ids`、`language_ids`、`phoneme_length`、`word2ph`
和前端/资源/词表版本。缓存另存音频绝对路径、源文件与行号、原始语言字段
`source_language`、完整音频时长及是否核验音频头。存在 `dataset` 时保留，防止审计样本失去来源。

[MeloPhonemeEmbedding](../enhance_cfm/phoneme_condition.py) 的接口为：

```text
phone_ids, tone_ids, language_ids: [B, L]
phoneme_lengths:                  [B]

h = (phone_embedding + tone_embedding + language_embedding) * sqrt(512)
h: [B, L, 512] → 右侧补零 → [B, T_mel, 512]
text_mask:                        [B, T_mel]
```

此处是有序音素前缀加 padding，不是重复音素至固定帧率或基于时长的强制对齐。
`collate_phoneme_records(..., mel_lengths=...)` 拒绝音素数超过对应 Mel 帧数的样本，
不静默裁掉文本。应在 CPU collate 时传入各条实际 Mel 长度。

正式训练使用 `G2PTextEmbedding` 替换 `DiT.text_embed`，接收打包后的 `[B,L,3]`
整型ID，复用原位置编码和 ConvNeXt。CFM loss、flow/noisy-Mel 输入投影、timestep/AdaLN
均沿用原模型。CFG 由原 CFM 控制，同时丢音素与 noisy Mel；音素空条件使用可训练的
null embedding。下方是基础连续embedding接口示意，正式训练使用封装好的G2P模块。
embedding 的 checkpoint 绑定词表 SHA 和协议，拒绝加载不同编号的状态。

```python
from enhance_cfm.phoneme_condition import collate_phoneme_records, MeloPhonemeEmbedding

# records 来自离线缓存；mel_lengths 是 CPU 上已知的实际帧数。
batch = collate_phoneme_records(records, mel_lengths=mel_lengths)
condition = MeloPhonemeEmbedding(text_dim=512).to(device)
batch = {key: value.to(device) for key, value in batch.items()}
h, text_mask = condition(**batch, seq_len=noisy_mel.shape[1])
# condition 应注册为模型子模块并纳入 optimizer；不要每个 batch 重新创建。
flow = dit.forward_with_text_embedding(
    x_t, cond, noisy_mel, h, time, text_mask=text_mask, mask=mel_mask,
)
```

文本前端在 CPU 离线运行；训练时只搬运整型 ID 和长度，可训练 embedding/CFM
应与主模型一起放 NPU。本次接口验证使用 CPU，不代表已验证正式 NPU 训练速度。

## 数据与运行

只使用有完整转录的原始整句音频，要求 `0.5 <= duration <= 10.0` 秒。
超过 10 秒直接排除，不使用随机裁剪后的片段配整句文本；声学侧后续由现有退化管线
生成 noisy Mel。现有 Emilia 转录是数据集已有标注，并非全部人工 GT。

安装脚本使用独立 `--target` 依赖，不覆盖正在运行的训练环境。需要系统
`espeak-ng`；`--verify-audio` 还需要支持对应音频格式的 SoundFile。
训练容器通过`setup_g2p_container.py`将固定eSpeak包安装到共享用户前缀，
运行时用`bash scripts/g2p_python.sh`加载；无需写系统目录，且已与本机502条审计结果逐项核对。
当前资产根为：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/melotts_phonemes_20261203
```

```bash
# 新建资产目录；已安装目录检查时可加 --skip-pip。
python scripts/setup_melo_phonemes.py \
  --output-root runs/melotts_phonemes_NEW \
  --proxy http://127.0.0.1:7890

# 在仓库根目录执行。ASSETS 可以指向上述现有资产目录。
ASSETS="$PWD/runs/melotts_phonemes_NEW"
PYTHONPATH="$ASSETS/dependencies:$PWD" \
MELO_PHONEME_ROOT="$ASSETS" \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/prepare_melo_phonemes.py \
  --input-jsonl /absolute/path/to/metadata.jsonl \
  --output-dir runs/phoneme_cache_NEW --verify-audio
```

输入至少包含 `id`、`text`、`language`、`duration`、`audio_path`（或 `wav`）。
无语言列可传 `--language`；已有语言不会被该参数覆盖。输出目录必须是新目录，
避免覆盖已有缓存。输出为成功的 `records.jsonl`、失败的 `rejected.jsonl` 和
条数/小时数/来源散列的 `summary.json`。`--limit` 仅供局部检查并会标记 partial。

安装先尝试 HF 国内镜像，失败时走指定代理下载固定版本的官方 tokenizer 文件。
运行前端时开启离线模式，不在数据 worker 内联网下载。
全量五百余万条文本尚未处理；当前 502 条混合审计缓存包含 URGENT 验证文本，
**不能作为训练清单**。正式缓存必须单独从 Emilia 训练元数据构建并核验最终条数/小时数。
