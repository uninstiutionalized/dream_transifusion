# Local dataset inventory

后续训练唯一有效数据入口是
[`configs/data/emilia_ovrl340_noise_full.yaml`](../configs/data/emilia_ovrl340_noise_full.yaml)。
数据规模、筛选规则和历史配方归档见[当前数据集总览](DATASET_INVENTORY_20261016.md)及
[`configs/data/dataset_registry.yaml`](../configs/data/dataset_registry.yaml)。

本页后面的 clean/noise/ASR 表是本地库存登记，不表示会自动加入后续训练；旧 data
recipe 已移到 `configs/data/archive/`。

2026-10-15 作者澄清：SenSE 未执行额外字符或 ASR/WER/CER 训练数据筛选，
见[筛选澄清记录](../experiment_docs/SENSE_DATA_FILTERING_CLARIFICATION_20261015.md)。
噪声来源还包括全量 ESC 与 Sound of Traffic；补充下载及完整性状态见
[噪声库更正记录](../experiment_docs/SOUND_OF_TRAFFIC_ESC_UPDATE_20261015.md)，
下载中的数据尚未接入当前训练配置。
ESC-US 最终进入噪声池时仅按源元数据排除明确出现
`speech`、`voice`、`talking`、`conversation`、`spoken`、`announcement` 的
片段；`people`/`human`/`crowd` 等场景词保留。

2026-10-08 的 Transfusion clean 配方曾限定为 Emilia 和 MLS，
按原始时长索引保留 0.5–30 秒（含端点），共 8,942,841 条 / 25,288.681410 小时。
英语/中文/其他语言按 7:2:1 抽样、组内文件等概率，
见[当前清单和采样方式](../experiment_docs/TRANSFUSION_LANGUAGE_SAMPLING_20261008.md)。

此前 Transfusion 训练清单恢复旧混合采样率来源并加入 Emilia：
普通 speech 严格 OVRL >3.40，情感/表达性来源暂保留旧采用成员等待规则决定。
该历史配方的总量、语种、情感风格明细及验证见
[混合采样率数据整理](../experiment_docs/MIXEDRATE_DATA_EMILIA_20261008.md)。
下面是历史磁盘库存与旧配置说明，不能据此判断当前实际采用量。

本页数量和库存状态来自原始扫描。2026-09-17 已确认相应训练语料位于
`CGY_WORK/dataset`，并将 SE/ASR 清单和路径元数据迁移到该目录。路径抽查结果见
[LOCAL_PATHS.md](LOCAL_PATHS.md)。

Counts are recursive audio-file counts. `hours` 为目录内全部音频文件时长合计（按文件 header 的 frames/sample_rate，未按通道加倍）。

### SE / ASR 训练实际用到的 split

库存行里的 `audio files` / `hours` 是**磁盘全量**；训练是否吃进官方 Dev/Eval/Test 取决于对应 `configs/manifests/*.json`（SE）或 `configs/asr_manifests/*.jsonl`（ASR），二者不必相同：

| 数据 | SE clean / noise filelist | ASR manifest |
| --- | --- | --- |
| **LibriTTS-R** | 现用全量 `libritts_r.json`（含 `dev-*` / `test-*`）；旁路 **train-only**：`configs/manifests/libritts_r_train.json`（354693 / 552.6h） | **仅 train**（`train-clean-100/360` + `train-other-500`） |
| **FSD50K** | 现用全量 `fsd50k.json`（`dev_audio`+`eval_audio`）；旁路 **train-only**：`configs/manifests/fsd50k_train.json`（`dev.csv` 中 `split=train`，36796 / 70.4h；不含 eval / val）；另有去人声全量子集 `fsd50k_no_human_voice.json` | —（不作 ASR） |
| **WHAM! noise** | 库存全量 `configs/manifests/wham_noise.json`（`tr`+`cv`+`tt`）；旁路 **train-only**：`configs/manifests/wham_noise_train.json`（仅 `tr/`，20000 / 58.0h）。**尚未写入现有 data config** | —（不作 ASR） |
| **Expresso（read）** | 现用 read 全量 `expresso.json`；旁路 **train-only**：`configs/manifests/expresso_train.json`（10388 / 10.1h，按官方 `splits/train.txt`） | **仅 train** |
| **MLS（各非英语）** | **仅 `train/`** | **仅 train** |
| **AISHELL-3** | **仅 `train/`** | **仅 train** |
| **Common Voice 15 en** | — | **仅 train** |
| **GigaSpeech** | — | **仅 XS**（非官方 eval） |
| Urgent26 SeniorTalk / EARS | 预仿真 **`simulation_train/clean`** 子集 | — |

其余 clean/noise（VCTK、ESD、LJSpeech、DNS、DEMAND、MusicCaps、RIR 等）本地无标准 train/dev/eval 目录划分进训练，或目录本身即训练用全集。现有 data config 仍指向全量 filelist（便于旧实验可比）；要用 train-only 时改 `filelist`/`weight` 指向上述旁路 manifest（脚本：`scripts/build_train_split_manifests.py`）。

## clean speech

| path | audio files | hours | sample rate | language | exists | notes |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/ESD` | 35000 | 29.1 | 16 kHz | zh + en | yes | Emotional Speech Dataset；20 说话人（0001–0010 中文、0011–0020 英文），各 1750 条；5 类情感 Angry/Happy/Neutral/Sad/Surprise，各 7000 条；单声道 16-bit WAV |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/VCTK-Corpus/wav48_silence_trimmed` | 44283 | 41.5 | 48 kHz | en | yes | CSTR VCTK Corpus；109 说话人（多口音英语）；silence-trimmed 48 kHz；仅 mic1；单声道 16-bit FLAC |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/expresso/audio_48khz` | 11954 | 42.4 | 48 kHz | en | yes | Expresso 表达性语音；4 说话人；read 11615（mono 24-bit）+ conversational 339（stereo 24-bit）；多风格（default/happy/sad/whisper 等）。**SE 训练** `configs/manifests/expresso.json` 用 **read 全量**（未按官方 train/dev/test 过滤） |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/LJSpeech-1.1/wavs` | 13100 | 23.9 | 22.05 kHz | en | yes | LJ Speech 1.1；单说话人女声朗读；单声道 16-bit WAV；单条约 1–10s |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/DNS-Challenge/datasets_fullband/clean_fullband/emotional_speech` | 187 | 0.07 | 48 kHz | en | yes | DNS5 子集，来自 CREMA-D（文件名 `SPEAKER_SENT_EMO_INT`）；51 说话人；情感 ANG/DIS/FEA/HAP/NEU/SAD；单声道 16-bit WAV；短片段约 1–3s |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/DNS-Challenge/datasets_fullband/clean_fullband/VocalSet_48kHz_mono` | 99 | 0.06 | 48 kHz | en | yes | DNS5 VocalSet 子集；14 说话人（偏男声）；含 arpeggios/excerpts/long/scales 等演唱技巧；单声道 16-bit WAV |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/LibriTTS-R` | 374999 | 583.1 | 24 kHz | en | yes | LibriTTS-R（已从 HF parquet 重建为标准目录结构）；7 个 split 齐全：`dev-clean`、`dev-other`、`test-clean`、`test-other`、`train-clean-100`、`train-clean-360`、`train-other-500`；音频为单声道 16-bit WAV。行数：dev.clean 5736、dev.other 4613、test.clean 4837、test.other 5120、train.clean.100 33232、train.clean.360 116426、train.other.500 205035。**SE 训练** `configs/manifests/libritts_r.json` = **7 split 全量（含 dev/test）**；ASR 见下方 ASR 表 |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_german` | 476805 | 1995.1 | 16 kHz | de | yes | MLS 德语；`train`/`dev`/`test` 齐全。train 469942 / 1966.5h，dev 3469 / 14.3h，test 3394 / 14.3h；单声道 16-bit FLAC；磁盘约 119G。**SE/ASR 训练仅用 train**（`configs/manifests/mls_german.json` / ASR jsonl） |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_dutch` | 380457 | 1579.7 | 16 kHz | nl | yes | MLS 荷兰语；train/dev/test 齐全。train 374287 / 1554.2h，dev 3095 / 12.8h，test 3075 / 12.8h；单声道 16-bit FLAC；磁盘约 89G。**SE/ASR 训练仅用 train** |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_french` | 263055 | 1096.7 | 16 kHz | fr | yes | MLS 法语；train/dev/test 齐全。train 258213 / 1076.6h，dev 2416 / 10.1h，test 2426 / 10.1h；单声道 16-bit FLAC；磁盘约 63G。**SE/ASR 训练仅用 train** |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_spanish` | 225494 | 937.7 | 16 kHz | es | yes | MLS 西班牙语；train/dev/test 齐全。train 220701 / 917.7h，dev 2408 / 10.0h，test 2385 / 10.0h；单声道 16-bit FLAC；磁盘约 52G。**SE/ASR 训练仅用 train** |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_italian` | 62133 | 257.8 | 16 kHz | it | yes | MLS 意大利语；train/dev/test 齐全。train 59623 / 247.4h，dev 1248 / 5.2h，test 1262 / 5.3h；单声道 16-bit FLAC；磁盘约 15G。**SE/ASR 训练仅用 train** |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_portuguese` | 39230 | 168.3 | 16 kHz | pt | yes | MLS 葡萄牙语；train/dev/test 齐全。train 37533 / 161.0h，dev 826 / 3.6h，test 871 / 3.7h；单声道 16-bit FLAC；磁盘约 9.7G。**SE/ASR 训练仅用 train** |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_polish` | 26075 | 107.9 | 16 kHz | pl | yes | MLS 波兰语；train/dev/test 齐全。train 25043 / 103.7h，dev 512 / 2.1h，test 520 / 2.1h；单声道 16-bit FLAC；磁盘约 6.4G。**SE/ASR 训练仅用 train** |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/DNS-Challenge/datasets_fullband/clean_fullband/read_speech` | 186743 | 245.0 | 48 kHz | en | yes | DNS5 `clean_fullband` 主体：**read_speech**（朗读语音，扁平目录）；单声道 16-bit WAV；文件名 `book_*_reader_*.wav`；磁盘约 79G |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/AISHELL-3/train/wav` | 63262 | 63.2 | 44.1 kHz | zh | yes | AISHELL-3 训练集；174 说话人（高质量中文录音室朗读）；单声道 16-bit WAV；目录结构 `{spk}/{utt_id}.wav` |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent26_track1_universal_se/urgent26_track2_se_dataset`（SeniorTalk clean 子集） | 47269 | 29.9 | 多为 16 kHz（另有少量 8 kHz） | en | yes | 无独立 SeniorTalk 原包；取自 URGENT 2026 预仿真 **train clean**。按 `meta.tsv` 的 `speech_uid` 以 `Elderly*` 筛选；约 162 说话人；FLAC。索引：`.../filelists/SeniorTalk_clean.{scp,filelist,uidmap.tsv}`。注意：为仿真管线写出的 clean（可能含官方默认 high-pass），非原始发行版目录 |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent26_track1_universal_se/urgent26_track2_se_dataset`（EARS clean 子集） | 8553 | 17.6 | 多采样率（44.1/32/24/22.05/16/8 kHz） | en | yes | 无独立 EARS 原包；取自 URGENT 2026 预仿真 **train clean**。按 `speech_uid` 形如 `M##_…` / `F##_…` 筛选；50 说话人（M1–M25、F1–F25）；FLAC。索引：`.../filelists/EARS_clean.{scp,filelist,uidmap.tsv}`。同样可能经仿真 high-pass，非原始 EARS 发行目录 |

同根目录 `MLS/mls_english` 故意未下载 train（仅有少量 dev/test），**不收录**。

## ASR / modality alignment

用于 ASR 任务训练（先做 modality alignment，使 pretrained speech encoder 能接入 Dream LLM）。下列统计针对本地已落地、可直接配对使用的子集。

| path | paired utts | hours | sample rate | text format | notes |
| --- | ---: | ---: | --- | --- | --- |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/gigaspeech/data/`（GigaSpeech **XS**） | 9389 | 10.0 | 16 kHz | 全大写；标点写成特殊 token（`<COMMA>` / `<PERIOD>` / `<QUESTIONMARK>` / `<EXCLAMATIONPOINT>`）；保留撇号（如 `THEY'RE`）与少量连字符 | 音频：`audio/xs_files/xs_chunks_0000/*.wav`（单声道 16-bit WAV，已切句）；文本：`metadata/xs_metadata/xs_chunks_0000_metadata.csv`（列 `sid`↔文件名 stem，`text_tn` 为转写）。来源 youtube/podcast/audiobook 混杂，**天然带噪、非 studio clean**；本机仅收录 XS（另有 dev/test 与更大 subset 的 metadata，未计入本行） |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/common_voice_15_0`（Common Voice 15.0 **en**） | train **1069734**（另有 dev 16385 / test 16386） | train **1688.3**（dev 27.3 / test 27.0） | 48 kHz | 自然大小写 + 常规标点（`.` `,` `"` `'` `-` `?` `!` 等）；非全大写、无 GigaSpeech 式 `<COMMA>` token | **训练用 `transcript/en/train.tsv`**（官方 speaker-disjoint 划分；`dev.tsv`/`test.tsv` 做验证/评测）。`validated.tsv` 是全部通过众包校验的超集（含 train∪dev∪test + 额外约 65 万条 / ~745 h），不宜直接当 train（与 test 说话人可能重叠）。音频：`audio/en/{train,dev,test,validated}/` 下 MP3（本机 train/dev/test 与 tsv 对齐；validated 目录主要存 validated 中不在 train/dev/test 的那部分），mono 64 kbps。文本列 `sentence`，`path` 列为 mp3 文件名。众包朗读，口音/设备多样，质量介于 studio clean 与 GigaSpeech 之间；`other`/`invalidated` 勿用于训练 |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_german` | train **469942**（dev 3469 / test 3394） | train **1966.5**（dev 14.3 / test 14.3） | 16 kHz | 全小写；无常规标点；仅保留 `'` 与少量 `-` | **有 ASR 标注**：各 split 下 `transcripts.txt`（`utt_id\\ttext`），与 `audio/{spk}/{book}/{utt_id}.flac` 配对抽查齐全。LibriVox 有声书朗读，偏 clean；单声道 16-bit FLAC |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_dutch` | train **374287**（dev 3095 / test 3075） | train **1554.2**（dev 12.8 / test 12.8） | 16 kHz | 同上（全小写、无标点，仅 `'`/`-`） | 同上；荷兰语 MLS |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_french` | train **258213**（dev 2416 / test 2426） | train **1076.6**（dev 10.1 / test 10.1） | 16 kHz | 同上（全小写、无标点，仅 `'`/`-`；法语撇号较多） | 同上；法语 MLS |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_spanish` | train **220701**（dev 2408 / test 2385） | train **917.7**（dev 10.0 / test 10.0） | 16 kHz | 同上（全小写、无标点，仅 `'`/`-`） | 同上；西班牙语 MLS |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_italian` | train **59623**（dev 1248 / test 1262） | train **247.4**（dev 5.2 / test 5.3） | 16 kHz | 同上（全小写、无标点，仅 `'`/`-`） | 同上；意大利语 MLS |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_portuguese` | train **37533**（dev 826 / test 871） | train **161.0**（dev 3.6 / test 3.7） | 16 kHz | 同上（全小写、无标点，仅 `'`/`-`） | 同上；葡萄牙语 MLS |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MLS/mls_polish` | train **25043**（dev 512 / test 520） | train **103.7**（dev 2.1 / test 2.1） | 16 kHz | 同上（全小写、无标点，仅 `'`/`-`） | 同上；波兰语 MLS。`mls_english` 无 train，**不收录** |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/VCTK-Corpus`（VCTK） | **43752** | **~41.0** | 48 kHz | 自然大小写 + 常规标点（`.` `,` `'` `?` `!` `-` 等） | 文本：`txt/{spk}/{uid}.txt`（每文件一句）；音频：`wav48_silence_trimmed/{spk}/{uid}_mic1.flac`（48 kHz 单声道 16-bit FLAC，已 silence-trim）。109 说话人（多口音英语）。44283 音频中有 txt 配对者 43752（318 条 txt 无对应音频、531 条音频无对应 txt）。Studio 录音，clean |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/ESD` | **34985**（全库 35000 wav 中有有效文本配对者） | **29.1** | 16 kHz | zh：自然中文 + 中文标点（`。` `，` `！` 等）；en：自然大小写 + 常规英文标点；文本旁另有情感标签列 | 每说话人 `{spk}/{spk}.txt`，格式 `utt_id\\ttext\\temotion`，wav 在 `{spk}/{Emotion}/{utt_id}.wav`。20 说话人×1750 条；**仅统计非空文本且能解析到对应 wav 的条目**（中文 0001–0010 共 17500 全配对；英文 0011–0020 中 15 条因 tsv 分隔损坏或缺行未计入）。情感朗读 studio 录音，偏 clean；同一句常跨 5 情感复读 |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/LibriTTS-R` | **374999**（7 split 全量；train 合计 354693） | **583.1**（train 合计 552.6） | 24 kHz | 自然大小写 + 常规标点（对应标准 LibriTTS 文本）；可按需使用原文/归一化版本 | 已重建为标准 LibriTTS-R 文件结构（非 parquet）：`{split}/{speaker}/{chapter}/{utt_id}.wav`，split 为 `dev-clean`、`dev-other`、`test-clean`、`test-other`、`train-clean-100`、`train-clean-360`、`train-other-500`。可直接按常规 LibriTTS 管线读取 wav + 对应文本；split 规模：dev.clean 5736 / 8.9h，dev.other 4613 / 6.4h，test.clean 4837 / 8.5h，test.other 5120 / 6.7h，train.clean.100 33232 / 53.6h，train.clean.360 116426 / 190.4h，train.other.500 205035 / 308.7h。LibriTTS 经 Miipher 音质修复，读朗读、偏 clean（other 相对更难）。**ASR 训练** `configs/asr_manifests/libritts_r.jsonl` = **仅 train 三 split**（与 SE 全量 filelist 不同） |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/AISHELL-3/train`（AISHELL-3） | **63262** | **63.2** | 44.1 kHz | `content.txt`：汉字+拼音+声调交替（`广 guang3 州 zhou1 …`）；需提取纯汉字作为转写 | 文本：`content.txt`（`utt_id.wav\t字 pinyin 字 pinyin …`）；音频：`wav/{spk}/{utt_id}.wav`（174 说话人，单声道 16-bit WAV 44.1 kHz）。另有 `label_train-set.txt` 含韵律标注。录音室朗读，clean |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/expresso`（Expresso **read** 部分） | **11615**（train 10388 / dev 636 / test 596） | **11.3** | 48 kHz | 自然大小写 + 常规标点；含少量非语言 markup（`<laugh>` `<breath>` 等）和重音标记（`*word*`） | 文本：`read_transcriptions.txt`（`utt_id\\ttext`）；音频：`audio_48khz/read/{spk}/{style}/base/{utt_id}.wav`（4 说话人×9 styles: confused/default/enunciated/happy/laughing/narration/sad/singing/whisper）。11615 条全部有有效文本配对。train/dev/test 划分见 `splits/`。Studio 录音，clean。**ASR 训练** 仅 train；**SE** 见上方 clean 表（read 全量） |

## noise

| path | audio files | hours | sample rate | language | exists | notes |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/FSD50K` | 51197 | 108.6 | 44.1 kHz | — | yes | Freesound Dataset 50k；200 类声音事件；`FSD50K.dev_audio` 40966 + `FSD50K.eval_audio` 10231；单声道 16-bit WAV；可变时长约 0.3–30s。**SE 训练** `configs/manifests/fsd50k.json` = **dev_audio + eval_audio 全量**（官方 eval 也进 noise 池；含约 11% `Human_voice`）。可选去人声子集：`configs/manifests/fsd50k_no_human_voice.json`（按 ground-truth 去掉 labels 含 `Human_voice` 的 5653 条；保留 **45544** / **97.7** h；脚本 `scripts/filter_fsd50k_manifest.py`） |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/wham_noise` | 28000 | 81.7 | 16 kHz | — | yes | WHAM!（WSJ0 Hipster Ambient Mixtures）环境噪声；官方三分：`tr`（train）20000 / 58.0h，`cv`（validation）5000，`tt`（test）3000；立体声 32-bit float WAV（时长按单通道波形计，未×2）。元数据在 `metadata/`。全量 manifest：`configs/manifests/wham_noise.json`；**train-only**：`configs/manifests/wham_noise_train.json`（仅 `tr/`）。尚未加入现有 SE data config |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/DEMAND/48k` | 288 | 24.0 | 48 kHz | — | yes | DEMAND 环境噪声（只用 48k）；18 场景×16 通道；每条约 300s；单声道 WAV。文件数虽少，总时长很长 |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/DNS-Challenge/datasets_fullband/noise_fullband` | 63810 | 177.1 | 48 kHz | — | yes | DNS5 fullband noise；扁平目录单声道 16-bit WAV；多数约 10s |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/RIRS_NOISES/pointsource_noises` | 843 | 5.9 | 16 kHz | — | yes | OpenSLR RIRS_NOISES 点源噪声（来自 MUSAN Freesound）；单声道 16-bit WAV；时长跨度大 |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/RIRS_NOISES/real_rirs_isotropic_noises`（isotropic noise） | 92 | 0.76 | 16 kHz | — | yes | 同目录内与真实 RIR 混放；按 `noise_list` / 文件名含 `noise`；训练作 noise 时勿把 RIR 扫进去 |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/MusicCaps/audio` | 5515 | 15.3 | 32 kHz | — | yes | MusicCaps 音乐片段；扁平目录单声道 16-bit WAV；多数约 10s；可作非语音干扰噪声 |

## RIR

| path | audio files | hours | sample rate | language | exists | notes |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/DNS-Challenge/datasets_fullband/impulse_responses` | 60248 | 16.8 | 48 kHz | — | yes | DNS5 fullband RIRs；SLR26 simulated 60000（small/medium/large 各 20000，mono 1s）+ SLR28 real 248（通道数 1/2/16/30 不等）；16-bit WAV。RIR 文件本身短，`hours` 仅表示冲激响应波形总长 |

### 已知但故意未收录

本机另有 OpenSLR 包 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/RIRS_NOISES`（含 `simulated_rirs/`、`real_rirs_isotropic_noises/` 等）。其中仿真/真实 RIR 与上方 DNS5 `impulse_responses`（SLR26/SLR28）**同源、文件名高度重叠**，只是 16 kHz 与 48 kHz 发行差异，降采样后仍非逐样本一致，但训练条件冗余很大。

因此 **RIR 节只保留 DNS5 48 kHz 这一套**，并非遗漏该目录。同包中 DNS 未覆盖的噪声部分（`pointsource_noises/`、isotropic noise）已收录在上方 **noise** 节。

## paired / offline simulation（非在线退化）

本仓库主训练默认是 clean + noise + RIR **在线退化**；下列为比赛方已离线造好的 noisy–clean 配对数据，用途不同，单独列出。

| path | audio files | hours | sample rate | language | exists | notes |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent26_track1_universal_se/urgent26_track2_se_dataset` | 436240 clean + 436240 noisy（train）；2200+2200（val） | train clean 侧合计约 709.3 h | 多采样率（见 `utt2fs`：8k–48k） | en/de/es/fr/zh 等 | yes | URGENT 2026 Track1 公开预仿真 noisy–clean 配对集（已解压，约 145G）。结构：`data/{train_simulation,validation}/`（scp/meta）+ `simulation_{train,validation}/{clean,noisy,log}`。train `speech_uid` 主源含 CommonVoice / LibriVox-DNS5 / MLS / LibriTTS / VCTK / SeniorTalk / EARS / Expresso / VocalSet 等；**不含 ESD**（许可）。官方更推荐动态混合；本包适合 val / 比赛分布对齐 / 抽取本地缺失 clean（见上方 SeniorTalk、EARS 子集） |)
