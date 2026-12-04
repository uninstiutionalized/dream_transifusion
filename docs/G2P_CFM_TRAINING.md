# G2P＋原始 CFM：数据准备与训练

模型名为 `g2p`，唯一正式配置是
[g2p_22x1024_10s_20k40k_8npu.yaml](../configs/sense_cfm_ascend/g2p_22x1024_10s_20k40k_8npu.yaml)。
使用 [g2p.yaml](../configs/phonemes/g2p.yaml) 中的 MeloTTS＋德语扩展前端。
早期自定义 `configs/phonemes/frontend.yaml` 已删除；S3、LongCat、Native、CTC 配置保留。

这是一条 oracle 转录条件基线：数据集已有转录→音素/声调/语言ID→三张可训练embedding→512维条件；
声学侧仍是 noisy Mel。当前不训练ASR，不通过Dream，也不把音素作为预测标签计算CE。
三张embedding、null embedding、原文本卷积和22层CFM均由flow matching loss训练。

| 参数 | 实际配置 |
|---|---|
| 初始化 | 随机初始化；没有预训练语义模型或CFM checkpoint |
| CFM | 22层、hidden1024、16 heads、text_dim512、4层文本ConvNeXt |
| 单机卡数 / 每卡预算 | 8 NPU / 76800 Mel帧，最多128条，动态分桶 |
| 两阶段更新 | 第一阶段20k；第二阶段新增40k，累计60k |
| 学习率 | 7.5e-5 → 1.5e-5；沿用原CFM调度 |
| warmup | 5000 → 0 updates |
| cond_drop_prob | 0.2，同时丢音素与noisy Mel |
| 推理CFG | 0.5，`token_and_noisy`；训练时不适用cfg_strength |
| 退化 | 原 `v2_stage1_balanced.yaml` → `v2_stage2_hard.yaml` |
| 数据 | Emilia完整0.5–10s原句，超过10s剔除，不随机裁剪 |
| 日志 | 用户指定W&B关闭，TensorBoard每100步（另记首步），JSONL保留每步原始值 |
| 固定生成验证 | 每10000累计updates保存不可变checkpoint并发布URGENT200请求 |

76800是**含padding帧预算**，不是保证每步都读满的有效音频量。名义预算仍是
8×76800×60000=36,864,000,000帧；整句≤10s子集与旧随机裁剪全量池不同，
有效音频量需看 `metrics.jsonl` 的 `valid_frames/audio_frames/audio_hours`，不能声称逐条数据或有效时长完全相同。

## 数据准备

下面命令从仓库根目录执行。G2P资源已经安装在
`runs/melotts_phonemes_20261203/`；安装和前端约定见[前端说明](MELO_PHONEME_FRONTEND.md)。
全量缓存已按[正式运行记录](../experiment_docs/G2P_PREFIXPAD_TRAINING_20261203.md)准备完毕并启动8卡训练；
检查其`pipeline_state.json`区分数据准备、提交和实际训练状态。
历史502条审计缓存含URGENT样本，**禁止作为训练输入**。

容器前端依赖已补齐：使用`bash scripts/g2p_python.sh <Python参数>`加载共享的固定依赖，
包括eSpeak二进制/词典。正式CFM训练使用镜像原Python，无须在线G2P。
首次容器配置可执行`python scripts/setup_g2p_container.py --asset-root runs/melotts_phonemes_20261203`。
以下为单进程准备示例；本次正式流程通过`--num-shards/--shard-index`划分完整字节区间并行处理，
全量打包必须收齐每个源文件的全部分片。

```bash
ASSETS="$PWD/runs/melotts_phonemes_20261203"
METADATA=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005/prepared/metadata

# CPU离线处理；原始音频不复制、不裁剪。也可分语言写到不同的新缓存目录。
PYTHONPATH="$ASSETS/dependencies:$PWD" MELO_PHONEME_ROOT="$ASSETS" \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/prepare_melo_phonemes.py \
  --input-jsonl "$METADATA/EN.jsonl" "$METADATA/ZH.jsonl" \
    "$METADATA/DE.jsonl" "$METADATA/FR.jsonl" "$METADATA/JA.jsonl" "$METADATA/KO.jsonl" \
  --output-dir runs/g2p_emilia_cache --verify-audio

# 新建按语言索引的cache、帧长索引和训练recipe；噪声/RIR沿用canonical父配方。
python scripts/pack_g2p_training_cache.py \
  --cache runs/g2p_emilia_cache --output runs/g2p_emilia_10s
```

训练默认读取上述输出的 `recipe.yaml` 和 `duration_index.json`。每语言源按成功样本的
完整时长加权，再使用原 FrameSampler 进行有放回采样、时长排序、组batch和打乱。
音素ID使用JSONL＋mmap偏移索引，worker不导入Melo依赖、不在线G2P。
波形采用原CFM的重采样/峰值规范化，再进入相同退化器；Mel前端在CPU，模型与embedding在NPU。

打包拒绝验证集来源、训练音频根目录之外的路径、重复ID/音频、不同前端版本、
未核验时长、超过10s和音素长度超过Mel帧长的记录。训练时再次检查实际解码时长，不用
`random_crop=False` 的隐式截断代替整句检查。
缓存、偏移和时长数组写SHA256；rank0在训练准备时校验，resume签名绑定配置/缓存描述符/词表。
`--limit`的部分缓存只能以`--diagnostic`打包，正式训练拒绝此类索引。

全量打包和散列校验已通过：5,143,465条、9504.11944小时，实际清单位于
`runs/g2p_emilia_10s/summary.json`；历史5,144,805条是前端筛选前的时长合格数。

## 固定验证

已生成：`runs/g2p_urgent200/phonemes.json`，200/200条转录成功。
该文件绑定固定清单字节SHA、词表和前端资源指纹，训练启动时会校验。
需要重新准备时写新输出路径，再更新新实验的训练配置：

```bash
PYTHONPATH="$ASSETS/dependencies:$PWD" MELO_PHONEME_ROOT="$ASSETS" \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/prepare_g2p_validation.py --output runs/g2p_urgent200_NEW/phonemes.json
```

原验证队列识别 `semantic_tokenizer.type=g2p`，交给 `urgent_validation/g2p.py`。
使用EMA、8步、CFG0.5、sway=-1、RMS匹配，计算现有DNSMOS/NISQA/CAcc/WER/CER。
G2P没有时间戳，不能把完整转录重复配给每个10s片段；因此本分支对固定200条都进行
**整句推理**，保留全部200条（最长约22.52s），不静默缩成118条。协议文件标明
`whole_utterance` 和 `comparable_chunk_protocol=false`，与10s切块基线比较时须注明。
输入保留原始幅度，词表/转录处理与训练缓存一致；BigVGAN使用仓库内已修复padding的实现。

## 启动入口

全量缓存准备完成后，在已分配的单节点8卡训练环境中执行。
本次授权的容器预处理→打包校验→VC提交控制器见[运行记录](../experiment_docs/G2P_PREFIXPAD_TRAINING_20261203.md)。
镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export CFM_CPU_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
accelerate launch --multi_gpu --num_machines 1 --num_processes 8 \
  --mixed_precision bf16 --num_cpu_threads_per_process 4 \
  -m enhance_cfm.train \
  --config configs/sense_cfm_ascend/g2p_22x1024_10s_20k40k_8npu.yaml \
  --step-plan 20k_40k --output runs/g2p_cfm_20k40k_8npu_NEW
```

输出包含 `resolved_config.yaml`、`model_<update>.pt`、每步 `metrics.jsonl`、
`tensorboard/`、实际音频帧数和每rank设备记录。续训使用同一配置、同一数据缓存及
`--resume <完整编号checkpoint>`。不要通过重新运行前端覆盖已被checkpoint绑定的缓存。
本轮验证范围与日志见[接入记录](../experiment_docs/G2P_CFM_INTEGRATION_20261203.md)。
