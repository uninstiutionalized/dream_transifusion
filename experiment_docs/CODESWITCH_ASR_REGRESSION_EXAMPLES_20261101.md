# CodeSwitch 增强后 ASR 变差样例（2026-11-01）

本记录比较同一批 1,000 条 ASRU-2019 CodeSwitch 音频的 `Raw → Qwen3-ASR` 和
`Raw → GSR-clean → Qwen3-ASR`。两次使用同一个 Qwen3-ASR-1.7B 后端和同一份 GT；
GSR 使用已有的 Dream 2 步、CFM 8 步、`cfg_strength=0.5` 输出。
模型 checkpoint、配置、输入/输出与作业来源见 [原实验记录](CODESWITCH_ASRU2019_TIMUSE_20261017.md)。

总体上，mixed CER 从 `0.05616` 变为 `0.06278`（`+0.00662`）：49 条变差、37 条变好、
914 条不变；mixed token error 从 `0.05057` 变为 `0.05721`。英文词 WER 从 `0.24799`
变为 `0.26258`，英文整句准确率从 `0.736` 变为 `0.725`。

下面选择 GSR-clean 相对 Raw 的 mixed CER 增幅最大的 10 条。`GT` 保留评测清单中的
token 空格，便于和原始评分逐字对应。每个目录包含 `raw.wav`、`gsr_clean.wav`、
`degraded.wav`、`gsr_stage2.wav` 和 `transcripts.txt`，可以直接试听：

`runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/`

| # | utterance | GT | Qwen Raw | Qwen GSR-clean | mixed CER | 音频目录 |
|---:|---|---|---|---|---:|---|
| 1 | ASRU-CS-TEST-12274 | `RESPECT 我 的 愿 望 是 世 界 和 平` | `Respect，我的愿望是世界和平。` | `Respect. My wish is world peace.` | 0 → 1.125 | [01](../runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/01_ASRU-CS-TEST-12274) |
| 2 | ASRU-CS-TEST-14578 | `一 点 也 不 输 给 专 业 跳 舞 的 DANCER` | `一点也不输给专业跳舞的dancer。` | 空 | 0 → 1.000 | [02](../runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/02_ASRU-CS-TEST-14578) |
| 3 | ASRU-CS-TEST-12309 | `伦 敦 的 DUKE'S BAR 的 调 酒 师 是 意 大 利 人` | `伦敦的Duke's Bar的调酒师是意大利人。` | 空 | 0 → 1.000 | [03](../runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/03_ASRU-CS-TEST-12309) |
| 4 | ASRU-CS-TEST-09544 | `今 天 的 DOLLAR 和 和 安 湖 小 记` | `今天的 dollar 和和安湖小记。` | 空 | 0 → 1.000 | [04](../runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/04_ASRU-CS-TEST-09544) |
| 5 | ASRU-CS-TEST-04298 | `ROOTS 日 本 东 京 都 港 区 六 本 木` | `Root，日本东京都港区六本木。` | 空 | 0.067 → 1.000 | [05](../runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/05_ASRU-CS-TEST-04298) |
| 6 | ASRU-CS-TEST-04704 | `首 尔 哪 里 有 LAP 我 想 去 买 同 款` | `首尔哪里有Lab？我想去买同款。` | 空 | 0.071 → 1.000 | [06](../runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/06_ASRU-CS-TEST-04704) |
| 7 | ASRU-CS-TEST-10169 | `也 祝 福 你 永 远 幸 福 额 GRAZE` | `也祝福你永远幸福，Grace。` | 空 | 0.143 → 1.000 | [07](../runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/07_ASRU-CS-TEST-10169) |
| 8 | ASRU-CS-TEST-06261 | `想 要 看 的 人 很 多 的 VIRTUALLY` | `想要看的人很多的《Virtualy》。` | `想要看的人很多的《Boucherie》。` | 0.059 → 0.529 | [08](../runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/08_ASRU-CS-TEST-06261) |
| 9 | ASRU-CS-TEST-11727 | `新 的 一 年 继 续 举 铁 我 爱 TOUGH GUY` | `新的一年，继续举铁！我爱Tough Guy。` | `新的一年，继续举铁！我爱塔夫盖。` | 0 → 0.444 | [09](../runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/09_ASRU-CS-TEST-11727) |
| 10 | ASRU-CS-TEST-13014 | `听 着 FICTION JUNCTION 突 然 去 看 高 达 SEED` | `听着《Fiction Junction》，突然去看《高达Seed》。` | `听着fiction，江辰突然去看高达seed。` | 0 → 0.296 | [10](../runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/10_ASRU-CS-TEST-13014) |

## 对重构是否错的初步检查

- 10 个样例的 Raw、GSR-clean、Stage2 GSR 文件都存在；每条的输入输出时长一致，GSR-clean 为 24 kHz，Raw 为 16 kHz。
- `gsr_clean/<utt>.wav` 与对应 shard 文件逐字节一致，ID 没有错位或重复；推理 manifest 的 `input_path` 与 `output_path` 也一一对应。
- GSR-clean 音频不是全零，文件时长完整，样例的 RMS 与 Raw 同量级。这些检查不能确认语音内容是否保留；目前只确认 ASR 转写发生变化，是否重构错需要对照试听，不能仅凭空转写或英文音译认定。
- 评测脚本 `scripts/qwen_asr_codeswitch_worker.py` 的 JSON `sample_rate=16000` 对应 ASR 归一化后的输入采样率，GSR WAV 文件实际是 24 kHz。本地 `qwen_asr` 实现读取文件 header 后会对非 16 kHz 输入执行 `librosa.resample`；没有发现把 24 kHz 直接当成 16 kHz 的代码路径。

逐条机器可读结果见 `runs/codeswitch_asru2019_timuse/asr_regression_examples_10_20261101/manifest.tsv` 和各目录的 `metadata.json`。
