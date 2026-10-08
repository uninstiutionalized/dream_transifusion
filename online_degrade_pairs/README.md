# 在线退化数据构造与 Prompt 系统说明

这个目录负责把 clean speech 在线构造成训练用的 `(clean, degraded, prompt)` 样本。它是当前 `enhance-dream-multicond` 第一阶段训练的数据入口，目标是让模型学习：给定退化音频的 acoustic/semantic condition，加上可选的自然语言复原指令，预测 clean audio 的 WavTokenizer tokens。

当前整体数据流是：

```text
clean audio files
  -> AudioFileDataset 读入、重采样到 48k、裁剪定长片段
  -> PairCollator 调用 AudioDegrader 在线生成 degraded_48
  -> AudioDegrader 返回 degrade_info，记录本次用了哪些退化
  -> DegradationPromptSampler 根据 degrade_info 抽取/填充 text prompt
  -> train.py 得到 batch:
       clean:      [B, C, T] 48k clean waveform
       degraded:   [B, C, T] 48k degraded waveform
       prompt:     list[str]
       metadata:   clean 音频路径和裁剪信息
       degrade_info / prompt_metadata: 调试和统计用
```

训练时，`train.py` 会继续做两件事：

```text
degraded_48 -> MelAcousticEncoder / WavLM condition encoder
clean_48 -> downsample 到 24k -> WavTokenizer target code ids
prompt -> Dream tokenizer -> instruction tokens
```

也就是说，这个目录只负责在线构造 48k clean/degraded pair 和文本 prompt；WavTokenizer 目标 token 的提取在训练主流程里完成。

## 文件职责

- `audio_file_dataset.py`
  - 扫描本地音频文件。
  - 支持 `.wav/.flac/.mp3/.ogg/.opus/.m4a/.aif/.aiff`。
  - 优先用 `soundfile` 读取，失败时回退到 `torchaudio.load`。
  - 把音频重采样到训练设定的 `sample_rate`，当前默认是 `48000`。
  - 转单声道或双声道，默认单声道。
  - peak normalize。
  - 随机裁剪或 padding 成固定长度。

- `audio_degrader.py`
  - 在线把 clean chunk 变成 degraded chunk。
  - 退化操作包括 dynamic EQ、RIR reverb、noise mixing、clipping、low-pass filtering、downsample/upsample。
  - 每次调用都会随机决定使用哪些退化，并返回 `degrade_info`。

- `pair_collator.py`
  - DataLoader 的 `collate_fn`。
  - 对 batch 内每条 clean 音频调用 `AudioDegrader`。
  - 堆叠 `clean` 和 `degraded` tensor。
  - 如果启用了 prompt library，则调用 `DegradationPromptSampler`，生成 `batch["prompt"]`。

- `prompt_sampler.py`
  - 根据 `degrade_info["applied"]` 选择 prompt bucket。
  - 支持 `primary / alt / professional` 三种 prompt style。
  - 支持 prompt dropout，让模型保留无文本条件下的复原能力。
  - 从 `noise_path` 解析 DEMAND 场景标签。
  - 从 GTU-RIR 的 `all_records.txt` 解析粗粒度房间和混响标签。
  - 用 context 替换 prompt 模板里的 `{noise_label}`、`{rir_label}` 等占位符。

- `prompt_library.json`
  - 结构化 prompt 库。
  - JSON 当前包含 24 个历史 bucket；运行时额外补入 codec、packet loss、microphone 三类 prompt。
  - 每个 bucket 包含：`primary=180`、`alt=900`、`professional=240`。
  - 还包含 `scene_aliases`，用于把数据集路径映射成自然语言场景词。

- `build_prompt_library.py`
  - prompt library 的生成脚本。
  - 如果之后想修改模板、增加类别、调整数量，改这个脚本后重新生成 `prompt_library.json`。

## AudioFileDataset

`AudioFileDataset` 只输出 clean waveform chunk。它不负责造噪声，也不负责 prompt。

输出样例：

```python
{
    "clean": Tensor[C, T],
    "metadata": {
        "path": ".../p225_001_mic1.flac",
        "sample_offset": 123456,
        "seconds_start": 2,
        "seconds_total": 8,
        "t_start": 0.25,
        "t_end": 0.75,
        "padding_mask": Tensor[T],
    },
}
```

关键点：

- 当前训练默认 `sample_rate=48000`。
- 所以 `clean` 是 48k waveform。
- 如果原始文件不是 48k，会在 dataset 内重采样到 48k。
- `sample_size = sample_rate * seconds`，例如 4 秒就是 `48000 * 4 = 192000` samples。
- `padding_mask` 只记录裁剪/padding 有效区域，目前训练主流程还没有使用它。

## AudioDegrader

`AudioDegrader` 输入 clean waveform：

```text
clean: [channels, samples]
```

输出 degraded waveform，形状不变：

```text
degraded: [channels, samples]
```

如果 `return_info=True`，还会返回 `degrade_info`。

### 退化顺序

每个退化先独立按概率抽样。如果数量超过 `max_degradations`，会无偏随机保留指定数量，避免固定顺序让后面的退化长期采不到。选中的效果再按以下物理顺序执行：

```text
1. dynamic_eq
2. reverb
3. noise
4. microphone
5. clip
6. lowpass
7. downsample
8. codec
9. packet_loss
```

每个退化都有自己的概率。默认配置大致是：

```text
noise_prob       = 0.9
reverb_prob      = 0.5
clip_prob        = 0.5
lowpass_prob     = 0.25
downsample_prob  = 0.25
dynamic_eq_prob  = 0.5
codec_prob       = 0.0
packet_loss_prob = 0.0
microphone_prob  = 0.0
```

后三项默认关闭，由 V2 配置显式启用，保证旧训练配置的行为可控。

### dynamic_eq

模拟频响不稳定或音色变化。

实现方式：

- 对整条样本应用 1 到 3 个 equalizer biquad。
- center frequency、gain、Q 都随机。
- 整段处理避免分窗时滤波器状态重置产生周期性接缝或点击声。

`degrade_info` 字段：

```python
{
    "applied": ["dynamic_eq"],
    "dynamic_eq": [
        {
            "start": 0,
            "end": 48000,
            "bands": [
                {"center": ..., "gain": ..., "q": ...},
            ],
        },
    ],
}
```

这些数值不会直接写入 prompt。prompt 只会使用粗粒度描述，例如 `unevenly colored frequency balance`。

### reverb

模拟房间混响。

实现方式：

- 从 `rir_paths` 扫描到的 RIR 文件中随机取一个。
- 读取并重采样到当前 `sample_rate`。
- 用 RIR 对 clean 做 1D convolution。
- 根据 RIR peak 对齐长度，保证输出和输入一样长。

`degrade_info` 字段：

```python
{
    "applied": ["reverb"],
    "rir_path": "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/bench/gtu-rir/.../rirData_9980.wav",
}
```

Prompt 系统会尝试从 `rir_path` 得到粗粒度空间标签。

### noise

模拟背景噪声或场景噪声。

实现方式：

- 从 `noise_paths` 扫描到的噪声文件中随机取一个。
- 重采样到当前 `sample_rate`。
- 裁剪或 repeat 到和 clean 一样长。
- 使用 active-RMS 估计有效语音和噪声功率，再按随机 SNR 混入 clean，避免长静音把实际 SNR 拉偏。

默认 SNR 范围：

```text
snr_db_range = (-5.0, 20.0)
```

`degrade_info` 字段：

```python
{
    "applied": ["noise"],
    "noise_path": "/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/DEMAND/48k/NRIVER_48k/NRIVER/ch01.wav",
    "snr_db": 8.7,
}
```

Prompt 不会写入具体 SNR 数值，只会写“remove river noise”或者“clean up the noisy background”这种自然语言。

### clip

模拟削波失真。

实现方式：

```python
degraded = degraded.clamp(-bound, bound)
```

默认 `bound` 范围：

```text
clip_range = (0.06, 0.9)
```

`degrade_info` 字段：

```python
{
    "applied": ["clip"],
    "clip_bound": 0.12,
}
```

Prompt 不写具体 bound，只根据粗粒度强弱变成：

```text
clipped
strongly clipped
```

### lowpass

模拟高频缺失、闷、带宽受限。

实现方式：

- 从候选 cutoff 中随机选一个。
- 使用 `torchaudio.functional.lowpass_biquad`。

默认候选：

```text
1000, 2000, 4000, 8000, 12000, 16000 Hz
```

`degrade_info` 字段：

```python
{
    "applied": ["lowpass"],
    "lowpass_cutoff": 4000,
}
```

Prompt 粗粒度映射：

```text
cutoff <= 4000  -> heavily muffled
cutoff <= 8000  -> bandwidth-limited
else            -> slightly dulled
```

### downsample

模拟低采样率、低分辨率、窄带音频。

实现方式：

```text
48k -> target_rate -> 48k
```

默认候选：

```text
2000, 4000, 8000, 12000, 16000, 24000, 32000 Hz
```

`degrade_info` 字段：

```python
{
    "applied": ["downsample"],
    "downsample_rate": 4000,
}
```

Prompt 粗粒度映射：

```text
rate <= 4000   -> telephone-like
rate <= 12000  -> narrowband
else           -> low-resolution
```

### microphone

模拟低质量消费级麦克风。它组合高通、低通、1 到 2 个宽带 EQ 和轻度软饱和，参数记录为 `microphone_highpass_hz`、`microphone_lowpass_hz`、`microphone_drive` 和 `microphone_eq`。

### codec

模拟通信和低码率编码。V2 混合使用 libsndfile 内存 round-trip 的 MP3/Opus、纯 Torch 的 8 kHz mu-law，以及 16 kHz 低比特 PCM；不会为每条样本启动外部进程。`degrade_info` 会记录 `codec_profile`、`codec_rate` 和适用时的 `codec_bits`。

### packet_loss

模拟 20 ms packet 的随机 burst erasure，并在缺口边界加入短 fade 以避免不真实的硬点击。V2 Stage 1 使用 2%-10% loss rate、最多连续 4 包，即最长约 80 ms；比基线常见的 5%-25%、连续 10 包更保守。`degrade_info` 会记录实际 loss rate、丢包数和 sample spans。

## PairCollator 输出 batch

启用 prompt 后，DataLoader 输出：

```python
{
    "clean": Tensor[B, C, T],
    "degraded": Tensor[B, C, T],
    "metadata": list[dict],
    "degrade_info": list[dict],
    "prompt": list[str],
    "prompt_metadata": list[dict],
}
```

字段说明：

- `clean`
  - 48k clean waveform。
  - 训练主流程会把它 downsample 到 24k，再交给 WavTokenizer encode 成 target codes。

- `degraded`
  - 48k degraded waveform。
  - 训练主流程会把它送给 MelAcousticEncoder；WavLM 分支会在内部转 16k。

- `metadata`
  - clean 文件路径、裁剪位置、padding mask 等。

- `degrade_info`
  - 本次在线退化用了哪些操作，以及噪声/RIR路径、cutoff、downsample rate 等。
  - 主要用于 prompt 采样和调试统计。

- `prompt`
  - 真正喂给 Dream tokenizer 的自然语言复原指令。

- `prompt_metadata`
  - prompt 的调试信息。
  - 包含 `prompt_style`、`prompt_key`、`prompt_context`。

示例：

```python
{
    "prompt": "Please get rid of both urban traffic noise and medium-sized reverberant room reverberation so the speech can sound clean and natural.",
    "prompt_style": "alt",
    "prompt_key": "noise+reverb",
    "prompt_context": {
        "noise_label": "urban traffic",
        "noise_source": "urban traffic noise",
        "rir_label": "medium-sized reverberant room",
        "reverb_space": "medium-sized reverberant room",
        "lowpass_label": "muffled",
        "downsample_label": "low-resolution",
        "clip_label": "clipped",
        "eq_label": "unevenly colored"
    }
}
```

## Prompt Library 结构

`prompt_library.json` 是结构化 JSON，顶层大致如下：

```json
{
  "version": 2,
  "description": "...",
  "style_prob_recommendation": {
    "primary": 0.55,
    "alt": 0.25,
    "professional": 0.20
  },
  "scene_aliases": {
    "noise_scenes": {...},
    "rir_scenes": {...}
  },
  "stats": {...},
  "buckets": {
    "noise": {
      "primary": [...],
      "alt": [...],
      "professional": [...]
    }
  }
}
```

### bucket

bucket 由退化类型决定。当前包含：

```text
generic
none
noise
reverb
clip
lowpass
downsample
dynamic_eq
codec
packet_loss
microphone
noise+reverb
noise+clip
noise+lowpass
noise+downsample
noise+dynamic_eq
reverb+clip
reverb+lowpass
reverb+downsample
reverb+dynamic_eq
clip+lowpass
clip+downsample
clip+dynamic_eq
lowpass+downsample
lowpass+dynamic_eq
downsample+dynamic_eq
multi
```

选择逻辑：

- `degrade_info["applied"]` 为空：使用 `none`。
- 有退化：按固定顺序归一化，比如 `['reverb', 'noise']` 会变成 `noise+reverb`。
- 如果组合 bucket 存在，直接使用组合 bucket。
- 两种及以上退化没有精确组合 bucket 时，使用 `multi` 和运行时 `{multi_effects}` 描述。
- 如果抽中 `generic_prob`，则忽略具体退化，使用 `generic`。

### style

每个 bucket 有三种风格：

- `primary`
  - 简洁、直接、任务型。
  - 例如：`Remove river noise from the speech and keep the speaker clear.`

- `alt`
  - 更口语化、更多样。
  - 例如：`Please clean away the river noise so the voice can sound clean and natural.`

- `professional`
  - 更偏技术/音频工程表述。
  - 例如：`Suppress river noise in the speech while preserving speaker identity.`

style 选择概率由 `DegradationPromptSampler` 控制：

```python
professional_prompt_prob = 0.2
alt_prompt_prob = 0.25
primary_prob = 1 - professional_prompt_prob - alt_prompt_prob
```

当前 `scripts/train.sh` 默认：

```bash
PROMPT_ALT_PROB=0.25
PROMPT_PROFESSIONAL_PROB=0.2
```

因此非 dropout 情况下，大致是：

```text
primary       55%
alt           25%
professional 20%
```

### prompt dropout

`prompt_dropout` 控制有多大概率把 prompt 置为空字符串：

```python
if random.random() < prompt_dropout:
    return ""
```

当前默认：

```bash
PROMPT_DROPOUT=0.1
```

作用：

- 让模型保留不依赖 text prompt 的基础增强能力。
- 防止模型过度依赖文本，忽略 acoustic condition。
- 为后续无 prompt 推理、或者 prompt 缺失场景留能力。

### generic prompt

`prompt_generic_prob` 控制有多大概率使用泛化复原指令，而不是精确退化指令。

当前默认：

```bash
PROMPT_GENERIC_PROB=0.1
```

作用：

- 避免训练时 prompt 总是“答案泄露”式地准确描述退化。
- 让模型也能处理用户只说“restore the speech”这种模糊请求。

## Prompt 占位符如何替换

`prompt_library.json` 里有些句子是模板，例如：

```text
Remove the {noise_label} background from the utterance and leave the speech natural.
```

这些 `{...}` 不会原样喂给模型。训练采样时会执行：

```python
prompt.format_map(context)
```

最终变成普通文本。

### 常用占位符

| 占位符 | 默认值 | 来源 |
| --- | --- | --- |
| `{noise_label}` | `noisy` | DEMAND/DESED 等 noise path 场景解析 |
| `{noise_source}` | `background noise` | `{noise_label} noise` 或默认背景噪声 |
| `{rir_label}` | `room` | GTU-RIR metadata 或 RIR path 粗标签 |
| `{reverb_space}` | `room` | 同 `{rir_label}` |
| `{lowpass_label}` | `muffled` | `lowpass_cutoff` 粗分类 |
| `{downsample_label}` | `low-resolution` | `downsample_rate` 粗分类 |
| `{clip_label}` | `clipped` | `clip_bound` 粗分类 |
| `{eq_label}` | `unevenly colored` | dynamic EQ 默认描述 |

如果某个占位符真的没有出现在 context 里，`_FormatContext.__missing__()` 会返回空字符串，避免程序报错。不过当前主要占位符都有默认值。

### 无 noise label 时会怎样

如果有 noise 退化，但没有 `noise_path`，或路径无法解析场景：

```python
context["noise_label"] = "noisy"
context["noise_source"] = "background noise"
```

模板会变成：

```text
Remove the noisy background from the utterance and leave the speech natural.
```

或者：

```text
Remove background noise from the utterance and leave the speech natural.
```

不会出现 `{noise_label}` 原样残留，也不会报错。

### 有 DEMAND label 时会怎样

例如 noise path：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/DEMAND/48k/NRIVER_48k/NRIVER/ch01.wav
```

`NRIVER` 会被映射成以下词之一：

```text
river
running-water
stream
```

因此模板可能变成：

```text
Remove the river background from the utterance and leave the speech natural.
Remove running-water noise from the speech and keep the speaker clear.
Please clean away stream noise so the voice can sound natural.
```

## 当前可用的数据集弱标签

### VCTK

当前 clean speech 默认来自：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/VCTK-Corpus/wav48_silence_trimmed
```

VCTK 还有文本转写：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/VCTK-Corpus/txt
```

当前数据流暂时没有把 VCTK transcript 接入 prompt。原因是 transcript 描述的是“说了什么”，而 restoration prompt 描述的是“要修什么”。第一阶段先避免把语音内容和修复指令混在同一个 prompt 里。

后续如果做 speech-aware instruction 或 target speaker extraction，可以考虑把 transcript 作为额外语义条件或辅助任务使用。

### DEMAND

当前 noise 默认来自：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/DEMAND
```

DEMAND 的目录名自带场景信息，是当前最重要的噪声弱标签来源。

已支持的场景包括：

```text
DLIVING   -> living-room / home interior / domestic room
DKITCHEN  -> kitchen / dish and appliance / domestic kitchen
DWASHING  -> washing-machine / laundry / washer
NFIELD    -> open-field / outdoor field / windy field
NPARK     -> park / outdoor park / public park
NRIVER    -> river / running-water / stream
PRESTO    -> restaurant / busy restaurant / dining-room
PCAFETER  -> cafeteria / canteen / crowded cafeteria
SCAFE     -> street-cafe / outdoor cafe / cafe terrace
SPSQUARE  -> public-square / crowd / open public square
STRAFFIC  -> street-traffic / road / urban traffic
TBUS      -> bus / vehicle cabin / bus interior
TCAR      -> car / car cabin / driving
TMETRO    -> metro / subway / train carriage
PSTATION  -> train-station / station concourse / platform
OMEETING  -> meeting-room / office meeting / group conversation
OHALLWAY  -> hallway / corridor / building hallway
OOFFICE   -> office / workspace / office room
```

例如 `STRAFFIC` 会让 prompt 更容易出现：

```text
urban traffic noise
road noise
street-traffic background
```

### GTU-RIR

当前 RIR 默认来自：

```text
/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/bench/gtu-rir
```

GTU-RIR 提供 `all_records.txt`，其中包含：

```text
roomDepth
roomWidth
roomHeight
rt60
roomId
...
```

采样器会根据 `rirData_*.wav` 的编号在 `all_records.txt` 中找对应记录，然后把具体数值转成粗粒度自然语言：

房间大小：

```text
small
medium-sized
large
measured
```

混响强度：

```text
short-reverb
moderately reverberant
reverberant
live-like reverberant
measured
```

组合后得到：

```text
small short-reverb room
medium-sized reverberant room
large live-like reverberant room
```

注意：prompt 不会写入具体 RT60 或房间尺寸数值，只写粗描述。

### RIR44k

RIR44k 当前主要通过路径名提供粗标签，例如：

```text
recorded room
measured acoustic space
room reverb
```

还没有像 GTU-RIR 那样做逐文件 metadata 解析。

### DESED

DESED 目录里有 event-label metadata，例如：

```text
Alarm_bell_ringing
Dog
Speech
...
```

当前默认 `NOISE_AUDIO` 还没有指向 DESED，因此训练默认不会用它。后续如果把 DESED 加入 `noise_paths`，可以继续扩展 prompt sampler，把 event label 转成更细的噪声描述。

## 训练脚本中的 prompt 参数

`scripts/train.sh` 当前相关默认值：

```bash
PROMPT_LIBRARY=${PROJECT_ROOT}/online_degrade_pairs/prompt_library.json
PROMPT_DROPOUT=0.1
PROMPT_GENERIC_PROB=0.1
PROMPT_ALT_PROB=0.25
PROMPT_PROFESSIONAL_PROB=0.2
PROMPT_SCENE_PROB=0.7
USE_TEXT_PROMPT=1
```

对应 `train.py` 参数：

```bash
--prompt-library
--prompt-dropout
--prompt-generic-prob
--prompt-alt-prob
--prompt-professional-prob
--prompt-scene-prob
--no-text-prompt
```

关闭 text prompt：

```bash
USE_TEXT_PROMPT=0 bash scripts/train.sh
```

提高专业 prompt 比例：

```bash
PROMPT_PROFESSIONAL_PROB=0.4 PROMPT_ALT_PROB=0.2 bash scripts/train.sh
```

更依赖场景化 prompt：

```bash
PROMPT_SCENE_PROB=1.0 bash scripts/train.sh
```

更像无 prompt baseline：

```bash
PROMPT_DROPOUT=0.5 bash scripts/train.sh
```

## 使用示例

```python
from online_degrade_pairs import AudioDegrader, create_pair_dataloader

sample_rate = 48000
sample_size = sample_rate * 4

degrader = AudioDegrader(
    sample_rate=sample_rate,
    audio_channels=1,
    noise_paths="/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/DEMAND",
    rir_paths="/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/bench/gtu-rir",
)

dataloader = create_pair_dataloader(
    audio_paths="/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/VCTK-Corpus/wav48_silence_trimmed",
    sample_rate=sample_rate,
    sample_size=sample_size,
    batch_size=2,
    degrader=degrader,
    prompt_library="/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/online_degrade_pairs/prompt_library.json",
    prompt_dropout=0.1,
    prompt_generic_prob=0.1,
    prompt_alt_prob=0.25,
    prompt_professional_prob=0.2,
    prompt_scene_prob=0.7,
)

batch = next(iter(dataloader))

clean = batch["clean"]
degraded = batch["degraded"]
prompts = batch["prompt"]
degrade_info = batch["degrade_info"]
prompt_metadata = batch["prompt_metadata"]
```

## 如何重新生成 prompt library

如果修改了 `build_prompt_library.py`，可以运行：

```bash
python online_degrade_pairs/build_prompt_library.py \
  --output online_degrade_pairs/prompt_library.json
```

生成后建议检查：

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path('online_degrade_pairs/prompt_library.json')
data = json.loads(p.read_text())
print('version:', data['version'])
print('buckets:', len(data['buckets']))
print('total prompts:', sum(sum(len(v) for v in b.values()) for b in data['buckets'].values()))
for key in ['noise', 'reverb', 'noise+reverb', 'multi']:
    print(key, {style: len(items) for style, items in data['buckets'][key].items()})
PY
```

当前期望输出量级：

```text
buckets: 24
total prompts: 31680
primary per bucket: 180
alt per bucket: 900
professional per bucket: 240
```

## 设计原则

1. Prompt 描述退化类型，不泄露具体数值。
   - 不直接写 SNR、cutoff、clip bound、RT60。
   - 只写 noisy、muffled、telephone-like、reverberant 等粗粒度描述。

2. Prompt 不替代音频 condition。
   - 音频 condition 仍然是主约束。
   - prompt 是可控复原意图，而不是唯一信息来源。

3. 保留无 prompt 能力。
   - 通过 `prompt_dropout` 让模型学会不依赖文本也能做基础增强。

4. 场景标签是弱监督。
   - DEMAND/GTU-RIR 的路径和 metadata 提供的是弱标签，不一定完全等价于听感。
   - 所以默认 `PROMPT_SCENE_PROB=0.7`，不是 1.0。

5. 语言表达要多样。
   - `primary` 保证任务明确。
   - `alt` 增强口语化和用户真实输入鲁棒性。
   - `professional` 增强技术描述和音频工程风格输入。

## 已知限制和后续方向

- 当前 prompt 主要是英文，因为 Dream tokenizer 和通用 LLM 预训练分布更适合英文指令起步。
- 目前没有把 VCTK transcript 接入 prompt，避免混淆“语音内容”和“复原任务”。
- DESED 的事件标签还没有正式接入 noise sampler，只预留了扩展方向。
- `prompt_library.json` 中有些句子是模板生成的，语法可能不是每一句都像人工精修，但训练上需要的是覆盖大量等价表达。后续可以抽样人工清洗高频模板。
- 当前组合 bucket 只覆盖二元组合和 `multi`，如果后续发现某些三元组合很重要，可以单独增加 bucket，例如 `noise+reverb+lowpass`。
- 未来做 target speaker extraction 时，prompt 系统需要新增“目标说话人描述 / reference speech condition / 多说话人分离意图”等字段，不能只沿用 restoration prompt。
