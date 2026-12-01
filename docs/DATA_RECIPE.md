# 当前训练数据、采样与评测口径

更新日期：2026-12-01。数目来自已保存的清单和审计，不是此次重新解码全部音频所得。模型、冻结关系和实验配置见[代码结构](CODE_LAYOUT.md)。

## 标准训练配方

统一入口是[emilia_ovrl340_noise_full.yaml](../configs/data/emilia_ovrl340_noise_full.yaml)，登记依据为[dataset_registry.yaml](../configs/data/dataset_registry.yaml)。

| 用途 | 数据与筛选 | 本地清单条数 | 原始保留时长 |
|---|---|---:|---:|
| clean speech | Emilia，calibrated DNSMOS **OVRL >3.40**，库存时长0.5–30s | 8,553,229 | 23,674.391855 h |
| noise | DNS＋DEMAND＋ESC-US＋Sound of Traffic；不含ESC-50 | 280,101 | 701.620229 h |
| room impulse response | DNS RIR | 60,248 | 16.788471 h |

clean是德/英/法/日/韩/中六语言，保留小时分别为294.434235、10390.585479、223.731408、296.243224、40.722898、12428.674611。采样权重按各语言/原采样率来源的保留时长设置，不采用历史7:2:1规则，也不把每种语言等概率抽样。

噪声分项为DNS 54,341条/150.832622h，DEMAND 96条/8.000107h，ESC-US 210,651条/292.570833h，Traffic 15,013条/250.216667h。各来源的排除语音方法不同，以registry为准，不能统一声称全部做了波形VAD。RIR时长属于滤波器资源，不计为模型看到的clean语音小时。

这些是**可采样库存**，不是一次训练必然遍历的音频量；库存时长也不是训练crop后的累计有效时长。

## 本地数据路径

所有路径基于`/aistor/sjtu/hpc_stor01/home/chenguanyu`。

| 资源 | 路径 |
|---|---|
| 数据根 | `CGY_WORK/dataset/` |
| Emilia分源packed清单 | `CGY_WORK/code/dream-gsr/runs/transfusion_emilia_packed_20261008/` |
| 中文32kHz清单 | `CGY_WORK/code/dream-gsr/runs/transfusion_emilia_mls_duration_20261008/packed/emilia_zh_sr32000.packed.json` |
| 标准时长索引 | `CGY_WORK/code/dream-gsr/runs/transfusion_clean_durations_emilia_full_20261018/index.json` |
| S3/LongCat历史CFM实际配置中的时长索引 | `CGY_WORK/code/dream-gsr/runs/cfm_emilia_uniform_30k60k_8npu_20261009/source/duration_index.json` |
| 合并噪声清单 | `CGY_WORK/dataset/noise_full_20261015/noise_all_no_esc50.json` |
| DNS RIR清单 | `CGY_WORK/code/dream-gsr/runs/sense_cfm_data_index/rir_sources_dns_rir.json` |

清单指向实际音频；目录名包含`mls`或`transfusion`不代表当前clean成员含MLS，也不代表正在训练Transfusion。这些`runs/`下的packed清单与duration index是正式依赖，不能作为smoke目录删除。Git只保存配方和来源说明，不上传数百万条音频或完整训练清单；迁移时须同步本地资产、重定位路径并核验解析后的配置。

## 在线退化和动态batch

1. 按保留时长选择clean source，源内有放回抽样。
2. 超过10s的音频随机截取最多10s；同一clean片段在线生成配对noisy。
3. 每65536条采样窗口按时长排序，按含padding的Mel帧预算组batch，再打乱batch及批内顺序。
4. 每卡最多128条；padding到**当前batch最长音频**。不是全部补至10s，也不是每个桶固定padding到上界。

第一阶段采用[balanced退化](../configs/degradation/v2_stage1_balanced.yaml)，第二阶段采用[hard退化](../configs/degradation/v2_stage2_hard.yaml)。具体噪声、混响、带宽、编解码和丢包等概率由对应YAML控制。

CFM波形24kHz，Mel hop256，帧率93.75Hz。`frames_per_rank=76800`等于每卡每更新819.2秒的**含padding预算上限**；实际有效秒数通常更低。音频条数由样本长度、帧预算及128条上限共同决定，并不是固定batch size。

## 20k＋40k应如何比较训练量

20k为阶段1更新数，40k为阶段2**新增**更新数，累计60k；阶段2保存的编号与TensorBoard横轴接续到60k。

| 实验 | 卡数×单卡帧预算×累计更新 | 名义Mel帧预算 | 已记录有效Mel帧 |
|---|---|---:|---:|
| S3 clean CFM | 8×76800×60000 | 36,864,000,000 | 34,310,979,946 |
| LongCat clean CFM | 8×76800×60000 | 36,864,000,000 | 34,310,979,946 |
| LongCat noisy CFM | 4×76800×120000 | 36,864,000,000 | 34,571,698,746 |
| Native联合历史实验 | 8×38400×60000 | 18,432,000,000 | 按运行日志核算；名义量仅标准一半 |
| CTC canonical重训 | 8×76800×60000 | 36,864,000,000 | 按运行日志核算；旧38400版本另计 |

上述实验accumulation为1。4卡的40k＋80k与8卡20k＋40k名义量相同；noisy LongCat的实际有效帧比S3约多0.76%，不是逐样本完全相同。新实验必须核验world size、单卡帧数、梯度累积、阶段边界和有效帧累计；不能把相同步数当作相同音频量。学习率等优化参数仍需另比。

## 历史数据与当前配方的区别

| 历史数据 | 本地数量 / 时长 | 区别 |
|---|---|---|
| ERT三指标交集 | 2,740,031 / 7,753.975732h | DNSMOS OVRL>3.4 **且** UTMOS>3 **且** NISQA>3；用于87.5k专项实验，标准Emilia没有采用这组三指标交集 |
| 历史MLS训练子集 | 389,612 / 1,614.289555h | 仅旧Emilia＋MLS配方使用，当前canonical不含MLS |

ERT评分表全表满足条件的3,013,988条包括未匹配本地音频的条目，不能报作可训练条数。筛选依据见[ERT记录](EMILIA_ERT_QUALITY_SUBSET_20261029.md)；旧配方保存在`configs/data/archive/`。存储体积见[统计口径](../experiment_docs/inventory_20261130/DATA_STORAGE.md)。

## 测试与每10k生成验证

- URGENT2026 track1 nonblind共有1023对；noisy固定为`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`，clean在同级`nonblind_with_label/simulation_non_blind/clean/0`。
- 固定200条监控清单为[urgent200_manifest.json](../configs/evaluation/urgent200_manifest.json)，按语言和时长分层抽样；总1546.24735秒，118条≤10s，82条>10s。
- 所有项目自有正式训练入口每10000个累计optimizer updates发布真实生成验证。完整DNSMOS、NISQA、CAcc/WER/CER写入TensorBoard及可导入W&B的记录，见[验证协议](URGENT200_VALIDATION.md)。完成状态以实际评分结果为准。
- 200条已用于训练监控，因此完整1023条结果**包含监控子集**，不能称完全独立留出集。train500是另一个训练分布诊断集，不并入URGENT均值。
- clean GT token属于oracle诊断，Dream预测token和noisy token属于实际增强路径；分组报告。长音频切块、CFG、EMA、幅度和采样参数必须随结果登记。

实验结果、checkpoint和输出路径见[实验资产总览](../experiment_docs/PROJECT_INVENTORY_20261130.md)。该索引是带日期快照，不代表实时训练/评测完成状态。
