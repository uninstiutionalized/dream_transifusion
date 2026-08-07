# Local dataset inventory

Counts are recursive audio-file counts. `hours` 为目录内全部音频文件时长合计（按文件 header 的 frames/sample_rate，未按通道加倍）。

## clean speech

| path | audio files | hours | sample rate | language | exists | notes |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/ESD` | 35000 | 29.1 | 16 kHz | zh + en | yes | Emotional Speech Dataset；20 说话人（0001–0010 中文、0011–0020 英文），各 1750 条；5 类情感 Angry/Happy/Neutral/Sad/Surprise，各 7000 条；单声道 16-bit WAV |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/VCTK-Corpus/wav48_silence_trimmed` | 44283 | 41.5 | 48 kHz | en | yes | CSTR VCTK Corpus；109 说话人（多口音英语）；silence-trimmed 48 kHz；仅 mic1；单声道 16-bit FLAC |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/expresso/audio_48khz` | 11954 | 42.4 | 48 kHz | en | yes | Expresso 表达性语音；4 说话人；read 11615（mono 24-bit）+ conversational 339（stereo 24-bit）；多风格（default/happy/sad/whisper 等） |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/LJSpeech/LJSpeech-1.1/wavs` | 13100 | 23.9 | 22.05 kHz | en | yes | LJ Speech 1.1；单说话人女声朗读；单声道 16-bit WAV；单条约 1–10s |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/datasets_fullband/clean_fullband/emotional_speech` | 187 | 0.07 | 48 kHz | en | yes | DNS5 子集，来自 CREMA-D（文件名 `SPEAKER_SENT_EMO_INT`）；51 说话人；情感 ANG/DIS/FEA/HAP/NEU/SAD；单声道 16-bit WAV；短片段约 1–3s |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/datasets_fullband/clean_fullband/VocalSet_48kHz_mono` | 99 | 0.06 | 48 kHz | en | yes | DNS5 VocalSet 子集；14 说话人（偏男声）；含 arpeggios/excerpts/long/scales 等演唱技巧；单声道 16-bit WAV |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/LibriTTS-R` | 374999 | 583.1 | 24 kHz | en | yes | LibriTTS-R（HF parquet，音频嵌在 `audio.bytes`）；7 个 split 分片齐全；全量行均可解码且无空 payload。行数：dev.clean 5736、dev.other 4613、test.clean 4837、test.other 5120、train.clean.100 33232、train.clean.360 116426、train.other.500 205035 |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/MLS/mls_german` | 476805 | 1995.1 | 16 kHz | de | yes | MLS 德语；`train`/`dev`/`test` 齐全。train 469942 / 1966.5h，dev 3469 / 14.3h，test 3394 / 14.3h；单声道 16-bit FLAC；磁盘约 119G |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/MLS/mls_dutch` | 380457 | 1579.7 | 16 kHz | nl | yes | MLS 荷兰语；train/dev/test 齐全。train 374287 / 1554.2h，dev 3095 / 12.8h，test 3075 / 12.8h；单声道 16-bit FLAC；磁盘约 89G |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/MLS/mls_french` | 263055 | 1096.7 | 16 kHz | fr | yes | MLS 法语；train/dev/test 齐全。train 258213 / 1076.6h，dev 2416 / 10.1h，test 2426 / 10.1h；单声道 16-bit FLAC；磁盘约 63G |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/MLS/mls_spanish` | 225494 | 937.7 | 16 kHz | es | yes | MLS 西班牙语；train/dev/test 齐全。train 220701 / 917.7h，dev 2408 / 10.0h，test 2385 / 10.0h；单声道 16-bit FLAC；磁盘约 52G |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/MLS/mls_italian` | 62133 | 257.8 | 16 kHz | it | yes | MLS 意大利语；train/dev/test 齐全。train 59623 / 247.4h，dev 1248 / 5.2h，test 1262 / 5.3h；单声道 16-bit FLAC；磁盘约 15G |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/MLS/mls_portuguese` | 39230 | 168.3 | 16 kHz | pt | yes | MLS 葡萄牙语；train/dev/test 齐全。train 37533 / 161.0h，dev 826 / 3.6h，test 871 / 3.7h；单声道 16-bit FLAC；磁盘约 9.7G |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/MLS/mls_polish` | 26075 | 107.9 | 16 kHz | pl | yes | MLS 波兰语；train/dev/test 齐全。train 25043 / 103.7h，dev 512 / 2.1h，test 520 / 2.1h；单声道 16-bit FLAC；磁盘约 6.4G |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/datasets_fullband/clean_fullband/read_speech` | 186743 | 245.0 | 48 kHz | en | yes | DNS5 `clean_fullband` 主体：**read_speech**（朗读语音，扁平目录）；单声道 16-bit WAV；文件名 `book_*_reader_*.wav`；磁盘约 79G |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent26_track1_universal_se/urgent26_track2_se_dataset`（SeniorTalk clean 子集） | 47269 | 29.9 | 多为 16 kHz（另有少量 8 kHz） | en | yes | 无独立 SeniorTalk 原包；取自 URGENT 2026 预仿真 **train clean**。按 `meta.tsv` 的 `speech_uid` 以 `Elderly*` 筛选；约 162 说话人；FLAC。索引：`.../filelists/SeniorTalk_clean.{scp,filelist,uidmap.tsv}`。注意：为仿真管线写出的 clean（可能含官方默认 high-pass），非原始发行版目录 |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent26_track1_universal_se/urgent26_track2_se_dataset`（EARS clean 子集） | 8553 | 17.6 | 多采样率（44.1/32/24/22.05/16/8 kHz） | en | yes | 无独立 EARS 原包；取自 URGENT 2026 预仿真 **train clean**。按 `speech_uid` 形如 `M##_…` / `F##_…` 筛选；50 说话人（M1–M25、F1–F25）；FLAC。索引：`.../filelists/EARS_clean.{scp,filelist,uidmap.tsv}`。同样可能经仿真 high-pass，非原始 EARS 发行目录 |

同根目录 `MLS/mls_english` 故意未下载 train（仅有少量 dev/test），**不收录**。

## noise

| path | audio files | hours | sample rate | language | exists | notes |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/FSD50K` | 51197 | 108.6 | 44.1 kHz | — | yes | Freesound Dataset 50k；200 类声音事件；dev 40966 + eval 10231；单声道 16-bit WAV；可变时长约 0.3–30s |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/DEMAND/48k` | 288 | 24.0 | 48 kHz | — | yes | DEMAND 环境噪声（只用 48k）；18 场景×16 通道；每条约 300s；单声道 WAV。文件数虽少，总时长很长 |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/datasets_fullband/noise_fullband` | 63810 | 177.1 | 48 kHz | — | yes | DNS5 fullband noise；扁平目录单声道 16-bit WAV；多数约 10s |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/RIRS_NOISES/pointsource_noises` | 843 | 5.9 | 16 kHz | — | yes | OpenSLR RIRS_NOISES 点源噪声（来自 MUSAN Freesound）；单声道 16-bit WAV；时长跨度大 |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/RIRS_NOISES/real_rirs_isotropic_noises`（isotropic noise） | 92 | 0.76 | 16 kHz | — | yes | 同目录内与真实 RIR 混放；按 `noise_list` / 文件名含 `noise`；训练作 noise 时勿把 RIR 扫进去 |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/MusicCaps/audio` | 5515 | 15.3 | 32 kHz | — | yes | MusicCaps 音乐片段；扁平目录单声道 16-bit WAV；多数约 10s；可作非语音干扰噪声 |

## RIR

| path | audio files | hours | sample rate | language | exists | notes |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/DNS-Challenge/datasets_fullband/impulse_responses` | 60248 | 16.8 | 48 kHz | — | yes | DNS5 fullband RIRs；SLR26 simulated 60000（small/medium/large 各 20000，mono 1s）+ SLR28 real 248（通道数 1/2/16/30 不等）；16-bit WAV。RIR 文件本身短，`hours` 仅表示冲激响应波形总长 |

### 已知但故意未收录

本机另有 OpenSLR 包 `/hpc_stor03/sjtu_home/yiwei.guo/datasets/RIRS_NOISES`（含 `simulated_rirs/`、`real_rirs_isotropic_noises/` 等）。其中仿真/真实 RIR 与上方 DNS5 `impulse_responses`（SLR26/SLR28）**同源、文件名高度重叠**，只是 16 kHz 与 48 kHz 发行差异，降采样后仍非逐样本一致，但训练条件冗余很大。

因此 **RIR 节只保留 DNS5 48 kHz 这一套**，并非遗漏该目录。同包中 DNS 未覆盖的噪声部分（`pointsource_noises/`、isotropic noise）已收录在上方 **noise** 节。

## paired / offline simulation（非在线退化）

本仓库主训练默认是 clean + noise + RIR **在线退化**；下列为比赛方已离线造好的 noisy–clean 配对数据，用途不同，单独列出。

| path | audio files | hours | sample rate | language | exists | notes |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `/hpc_stor03/sjtu_home/yiwei.guo/datasets/urgent26_track1_universal_se/urgent26_track2_se_dataset` | 436240 clean + 436240 noisy（train）；2200+2200（val） | train clean 侧合计约 709.3 h | 多采样率（见 `utt2fs`：8k–48k） | en/de/es/fr/zh 等 | yes | URGENT 2026 Track1 公开预仿真 noisy–clean 配对集（已解压，约 145G）。结构：`data/{train_simulation,validation}/`（scp/meta）+ `simulation_{train,validation}/{clean,noisy,log}`。train `speech_uid` 主源含 CommonVoice / LibriVox-DNS5 / MLS / LibriTTS / VCTK / SeniorTalk / EARS / Expresso / VocalSet 等；**不含 ESD**（许可）。官方更推荐动态混合；本包适合 val / 比赛分布对齐 / 抽取本地缺失 clean（见上方 SeniorTalk、EARS 子集） |)
