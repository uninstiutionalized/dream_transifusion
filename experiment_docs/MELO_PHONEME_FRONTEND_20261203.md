# MeloTTS 音素条件前端核验（2026-12-03）

用户要求先提交现有代码，再沿用 MeloTTS 的多语种处理体系。修改前快照已提交：
`d32a4df`（`Save clean CTC conditioning and multilingual frontend before MeloTTS integration`）。
Melo 集成是该快照之后的工作区改动；本次未 push，也未启动音素条件训练。

## 代码和固定协议

- [前端说明](../docs/MELO_PHONEME_FRONTEND.md)
- [策略配置](../configs/phonemes/g2p.yaml)，后来统一命名为 G2P；正式训练接入见[G2P记录](G2P_CFM_INTEGRATION_20261203.md)。
- [前端实现](../enhance_cfm/melo_phonemes.py)、[embedding/collate](../enhance_cfm/phoneme_condition.py)
- [资产安装](../scripts/setup_melo_phonemes.py)、[缓存预处理](../scripts/prepare_melo_phonemes.py)
- 上游：`myshell-ai/MeloTTS@209145371cff8fc3bd60d7be902ea69cbdb7965a`。
- 词表 SHA256：`307767447c20115d841ce50d3218cdca8a5d55c02a75bcfbbd88e3168eb9188c`。
- 资源/适配器指纹：`48d90c83a16648614ed0b35882e39856fe2d966fd3d4d0e447678e52cea153ce`。
- 条件是整句转录音素；不裁剪原始音频；声学条件仍为 noisy Mel。

以下相对运行路径均位于：
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/`。
安装资产、独立依赖、上游 LICENSE、源文件散列、NLTK 和 tokenizer 字典都在
`runs/melotts_phonemes_20261203/`，运行无须下载 TTS/BERT 权重。

## 已完成核验

| 检查 | 结果 | 记录 |
|---|---|---|
| 六种官方语言的 phone/tone/language ID 与原版逐项比较、中英混合、德语扩展、错误输入/缓存拒绝 | 10 tests passed | `runs/melotts_phonemes_20261203/frontend_tests.log` |
| padding 不误删边界、checkpoint 词表协议、真实 SenSE DiT 前向/反向梯度 | 3 tests passed | `runs/melotts_phonemes_20261203/embedding_tests.log` |
| 真实整句音频头核验＋文本转固定 ID | 502/502 成功，0 拒绝，0.826722 小时 | `runs/melotts_phonemes_20261203/audit_cache_v2/summary.json` |
| 真实缓存→collate→512维 embedding，长度、有限数值及 padding 核验 | 502 条、32 个 CPU batch 全通过；最长180个音素单元 | `runs/melotts_phonemes_20261203/cache_embedding_check.json` |
| 缓存语言别名及来源保留 | eng→en、zho→zh，保留原字段与 dataset；ID与原缓存一致 | `runs/melotts_phonemes_20261203/alias_check/` |

缓存 embedding 检查按 `floor(decoded_seconds * 24000 / 256)` 指定目标长度，
用于验证接口形状，不包含真实 Mel 提取或音频生成。语言别名检查的两条输入在
`runs/melotts_phonemes_20261203/alias_check_input.jsonl`，日志为同级 `alias_check.log`。

原始抽查输入：`runs/phoneme_frontend_20261202/audit_v2/records.jsonl`。
输入字节 SHA256：`3c1632c74d7cc71e8a7b6f26166ca7e8db34326cc11e9a7875709ee07d15b043`。
新缓存：`runs/melotts_phonemes_20261203/audit_cache_v2/records.jsonl`；
同目录 `rejected.jsonl` 为空。502 条包括 Emilia 六语言各 64 条，以及
URGENT200 中完整时长≤10s 的 118 条（英文 76、中文 42）。

| 语言 | 条数 |
|---|---:|
| 英文 | 140 |
| 中文 | 106 |
| 德语 | 64 |
| 法语 | 64 |
| 日语 | 64 |
| 韩语 | 64 |

西班牙语经过原版一致性回归，没有包含在这 502 条真实音频抽查中。
转换成功率不是人工发音准确率，不是 DNSMOS/ASR 或 CFM 生成质量。
审计集合混有验证集，不能直接用于训练。

第一版 `audit_cache_v1/` 有 40 条德语失败：Unicode NFD 把 IPA `ç` 拆成
`c` 和组合符，超出固定词表。已保留原始 IPA 字符并加回归，v2 全部通过。
eSpeak stdin 使用结尾换行，防止本机 1.50 漏读末字符。

CPU 模型接口检查在现有自有容器 `6fe9680821f1` 中执行，镜像为
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
只运行小型 CPU DiT 检查；没有占用训练 NPU，也没有 VC job。
checkpoint、采样步数、单卡 batch、目标 update、学习率、warmup、
`cond_drop_prob`、`cfg_strength` 均不适用于此次前端核验。
按用户此前要求，前端检查使用本地 JSON/日志，不启用 W&B。

## 复现检查

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=runs/melotts_phonemes_20261203/dependencies:. \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pytest tests/test_melo_phonemes.py -q -p no:cacheprovider

# 需要 PyTorch 的环境；使用 CPU，不需要分配 NPU。
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pytest tests/test_phoneme_condition.py -q -p no:cacheprovider

PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=runs/melotts_phonemes_20261203/dependencies:. \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/prepare_melo_phonemes.py \
  --input-jsonl runs/phoneme_frontend_20261202/audit_v2/records.jsonl \
  --output-dir runs/melotts_phonemes_20261203/audit_cache_NEW --verify-audio
```

前端与接口准备已完成；全量训练缓存、正式训练入口和新模型效果尚未验证。
后续训练需独立接入完整整句音频清单、缓存 ID、embedding 参数及一致的 CFG/验证路径，
不能将此前音频随机裁剪的数据管线直接套在整句转录上。
