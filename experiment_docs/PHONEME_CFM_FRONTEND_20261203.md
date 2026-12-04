# 多语种音素 CFM：整句短音频与 G2P 前端

**历史版本**：此处记录早期自定义 G2P。用户选择沿用 MeloTTS 后，当前方案改为
[MeloTTS 前端](../docs/MELO_PHONEME_FRONTEND.md)，新核验见
[MeloTTS 实验记录](MELO_PHONEME_FRONTEND_20261203.md)。下文结果保留用于复现，不能与新词表混用。
早期前端配置已按用户要求删除，以下旧命令仅适用于 Git 快照 `d32a4df`。

用户要求先修复多语种 G2P，原始完整音频超过 10 秒暂不参与本实验。
本次完成 CPU 文本前端和数据索引检查，**尚未启动音素 CFM 训练**。
模型设计为转录 → 音素 ID → 原 CFM 的语义 embedding，音频条件仍为 noisy Mel。
现有 clean-CTC 训练及 canonical 数据配置不改动。

## 代码与环境

- 前端：[enhance_cfm/phonemes.py](../enhance_cfm/phonemes.py)。
- 历史策略：`configs/phonemes/frontend.yaml`（已删除，见 Git 快照 `d32a4df`）。
- 依赖：[requirements.txt](../configs/phonemes/requirements.txt)。
- 安装：[scripts/setup_phoneme_frontend.py](../scripts/setup_phoneme_frontend.py)。
- 抽查：[scripts/probe_multilingual_phonemes.py](../scripts/probe_multilingual_phonemes.py)。
- 回归：[tests/test_phoneme_frontend.py](../tests/test_phoneme_frontend.py)。
- 根目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`。
- 独立依赖：上述根目录下 `runs/phoneme_frontend_20261202/dependencies/`。
  NLTK 数据在同级 `nltk_data/`，官方资源 URL、字节数及 SHA256 保存于
  `nltk_data/sources.json`。NLTK 通过本机代理从官方仓库下载，Python 包来自清华镜像。
- 系统 `/usr/bin/espeak-ng`，版本 1.50；各 Python 前端实际版本见审计 `summary.json`。
  这是离线 CPU 文本处理环境，不把这些依赖注入正在运行的训练环境。

| 语言 | 前端 | 输出单元及修复 |
|---|---|---|
| 中文 | pypinyin 0.55 + CC-CEDICT + 变调规则 | 声母/韵母/声调；修复银行/行长多音字、ü/v、嗯等成音节鼻音，保留轻声 |
| 英文 | g2p_en + CMUdict + POS tagger | ARPABET，保留重音；CFM/ASR 等缩写按字母读 |
| 德语、法语、西班牙语 | eSpeak NG | IPA；stdin 必须以换行结尾，否则 1.50 会漏末字符，造成发音错误或误切语言 |
| 日语 | pyopenjtalk-plus + 内置 OpenJTalk/Sudachi 词典 | OpenJTalk 音素，解析汉字读音；显式禁用可选 ONNX nani 模型，不在处理途中下载模型 |
| 韩语 | g2pk2 + MeCab | 先处理连音/音变，再分解为发音后的 jamo；验证 국물→궁물、같이→가치 |

跨文字系统按片段路由；德法西语中夹英文句子使用本地 Lingua 分段。
eSpeak 标记出的英文借词保留 `en-ipa:` 命名空间，不能当成 g2p_en 的 ARPABET。
各语言 phonetic unit 以语言前缀区分，不声称已经统一为同一 IPA 音素集。
转录为生僻专名、同字母系统混语或本身有 ASR 错误时仍可能误读；成功转换不是人工发音准确率。
不支持的字符或语言明确报错，不能悄悄产生空条件或整句改用英文。

## 数据范围

父配方为 `configs/data/emilia_ovrl340_noise_full.yaml`，只筛完整时长
`0.5 <= duration <= 10.0`；不随机裁剪，不用整段文本配局部波形。
使用本地 Emilia 原有 `prepared/metadata/{EN,ZH,DE,FR,JA,KO}.jsonl` 转录。
这些文本来自已有数据集标注，不能都称为人工 clean GT。

| 语言 | 时长索引合格条数 | 原始时长 h |
|---|---:|---:|
| 中文 | 2,930,736 | 5,373.476 |
| 英文 | 1,959,583 | 3,710.560 |
| 德语 | 65,996 | 118.995 |
| 法语 | 51,661 | 92.803 |
| 日语 | 126,251 | 192.174 |
| 韩语 | 10,578 | 18.523 |
| 合计 | **5,144,805** | **9,506.531** |

审计目录的 `duration_inventory.json` 和每源 `*.indices.u32le` 记录了父清单中的
保留行号及父来源 SHA256。此数量是**时长索引筛选规模**，尚未完成五百余万条
文本的全量 G2P；正式数据构建还必须核验文本非空、G2P 成功及解码后的完整音频
确实不超过 10 秒。若实际解码超过上限，应剔除，不能截取后继续使用整句文本。
该子集不同于历史全量训练池，后续结果单独登记。

## 核验结果

- 七项语义回归检查通过：中文多音字/声调/ü/语气词、日语汉字、韩语音变、
  英文重音/缩写、eSpeak 末字符/法语撇号、混语与未知输入拒绝、完整时长门槛。
- Emilia 六语言各 64 条，使用固定种子按文件字节位置抽查，不是均匀行采样。
- 固定 URGENT200 中完整时长不超过 10 秒的 118 条全部检查，其中中文 42 条、英文 76 条；此抽查没有覆盖西班牙语。
- 修复后 **502/502** 转换成功；无静默未知语言替代。此统计衡量程序覆盖，
  不等于 100% 发音正确，也不是增强质量指标。
- 最终结果绝对路径：
  `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/phoneme_frontend_20261202/audit_v2/summary.json`。
  同目录 `records.jsonl` 保存文本、语言分段、音素序列和逐条状态。
- 第一轮 `audit_v1/` 保留用于解释修复：492/502 成功，失败涉及中文 ü/鼻音及拉丁文字混语。
- 仅 CPU 文本预处理；无训练/推理 checkpoint、VC job、NPU 分配或生成采样步数。
  学习率、warmup、CFG/cond_drop_prob 均不适用于此次前端检查。
  遵循用户最新要求关闭 W&B，保存结构化 JSON；训练若启动再使用 TensorBoard 每 100 步。

## 复现

```bash
python scripts/setup_phoneme_frontend.py \
  --output-root runs/phoneme_frontend_NEW \
  --proxy http://127.0.0.1:7890

PYTHONPATH="$PWD/runs/phoneme_frontend_NEW/dependencies:$PWD" \
NLTK_DATA="$PWD/runs/phoneme_frontend_NEW/nltk_data" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m pytest tests/test_phoneme_frontend.py -q -p no:cacheprovider

PYTHONPATH="$PWD/runs/phoneme_frontend_NEW/dependencies:$PWD" \
NLTK_DATA="$PWD/runs/phoneme_frontend_NEW/nltk_data" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python scripts/probe_multilingual_phonemes.py \
  --frontend legacy --output-dir runs/phoneme_frontend_NEW/audit --samples-per-language 64
```

现有环境只校验资源可加 `--skip-pip`；依赖安装拒绝覆盖非空依赖目录。
