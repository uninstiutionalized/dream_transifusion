# URGENT200早期指标能否反映最终全量相对趋势

2026-12-02。使用已完成的36个checkpoint验证结果，与各模型最终URGENT2026 nonblind 1023条结果对比；没有重训或重新推理。关注模型间的相对排序，不把早期验证分数当作最终绝对分数预测。

## 结论

- 对当前实验规模和协议，在模型最终性能差距较大的情况下，**20k URGENT200 验证集结果已经能够较好反映最终收敛性能的好坏**：S3 在20k已经明显领先，Native在20k已经明显落后，之后的完整URGENT排序没有改变。以后新实验可把20k真实生成验证作为第一次收敛性筛选点，优先淘汰明显落后的方案。
- 20k筛选结论主要用于识别大差距；若模型在20k的CAcc或DNSMOS OVRL接近，不能据此决定最终名次，应继续观察30k/40k。该结论来自当前五组模型的回顾性证据，不是对所有架构的普适阈值。
- CAcc在20k已明显分出S3较好、Native较差；30k时LongCat与CTC的差距也更清楚。按相同实际update比较，40k、50k、60k的五组CAcc排序都与最终全量一致，Spearman排序相关为1.0；10k～30k为0.9，差别仅为两种LongCat顺序。
- NISQA在10k的排序与最终明显不同，20k仍有CTC/LongCat顺序交叉；30k起已呈现S3 > LongCat > CTC > Native的大趋势。因而20k首次判断、30k复核，比用10k质量指标判定最终效果更稳妥。
- 这只是当前五个实验的回顾证据，不足以保证任意新架构在固定步数后保持排序。WER比CAcc波动更大：50k时CTC的验证WER短暂优于两种LongCat，而最终全量顺序相反。
- 两个模型相差很小仍不能精确排名。40k noisy/clean LongCat的CAcc相差0.0074，按语言×时长分层的配对bootstrap 95%区间为[-0.0209, 0.0369]，跨越零。

## CAcc实测

| 系统 / 条件 | 验证20k | 验证30k | 验证40k | 验证最终 | URGENT1023最终 |
|---|---:|---:|---:|---:|---:|
| S3 clean GT + CFM | 0.8385 | 0.8943 | 0.9069 | 0.9150 | 0.9109 |
| LongCat noisy token + CFM | 0.6104 | 0.6324 | 0.6602 | 0.7000 | 0.7054 |
| LongCat clean GT + CFM | 0.6351 | 0.6344 | 0.6528 | 0.6766 | 0.6784 |
| OmniASR-CTC + CFM | 0.6086 | 0.5931 | 0.6043 | 0.6402 | 0.6516 |
| Native Audio DLM + CFM | 0.2581 | 0.1554 | 0.2099 | 0.2786 | 0.1676 |

表中20k/30k/40k是各实验的真实累计update；最终为noisy LongCat 120k，其余60k。它们不是等训练量架构消融：noisy LongCat为4卡76800 frames/rank；Native为历史8卡38400；其余为8卡76800。S3/clean LongCat使用oracle clean token，其他三组使用noisy输入的token或latent，不能将本表归因为纯encoder优劣。

若按noisy LongCat两倍update对齐其他76800 frames/rank八卡模型的名义训练量，20k/40k、30k/60k、40k/80k等检查点的五组CAcc顺序已经与最终一致。Native仍为历史半预算，不能因此声称五组均等训练量；实际音频小时另见各`metrics_summary.json/training_window_scalars`。

## 排序统计与抽样不确定性

下表按相同真实update比较，各列都是与各自最终1023条结果的Spearman相关；只有5组模型，不作为跨实验的一般预测器。

| update | CAcc | WER | NISQA MOS | DNSMOS OVRL |
|---:|---:|---:|---:|---:|
| 10k | 0.9 | 1.0 | -0.6 | -0.9 |
| 20k | 0.9 | 0.9 | 0.7 | 0.4 |
| 30k | 0.9 | 0.9 | 0.9 | 0.9 |
| 40k | 1.0 | 1.0 | 0.9 | 0.6 |
| 50k | 1.0 | 0.7 | 0.9 | 0.9 |
| 60k | 1.0 | 0.9 | 1.0 | 1.0 |

配对bootstrap：固定200个ID，按语言和≤10s/>10s分层、层内有放回抽样5000次，NumPy seed=20261202；每次按总字符编辑数/总参考字符数重新计算corpus CAcc，不平均逐条CER。95%百分位区间：

- 20k S3 − clean LongCat：[0.1652, 0.2443]；CTC − Native：[0.3069, 0.3941]，明显差距已能看出。
- 20k clean LongCat − CTC：[-0.0018, 0.0564]，尚不能稳定区分。
- 30k clean LongCat − CTC：[0.0074, 0.0760]；40k：[0.0050, 0.0992]，支持这一差距，但未做多重比较校正。
- 30k noisy − clean LongCat：[-0.0299, 0.0277]；40k：[-0.0209, 0.0369]，细小名次仍不稳。

同一份历史最终输出中，取出固定200条再评分，以及余下823条评分，CAcc排名均为S3 > noisy LongCat > clean LongCat > CTC > Native。说明这个子集能保留当前实验的大方向。它本来就是1023条的一部分，此检验不是独立外部测试。

Native的本次60k验证CAcc=0.2786，而历史最终全量=0.1676；历史全量输出中的同200条仅0.1747。该差异不能只归因于抽样，重复生成或运行实现因素尚需单独审计；这里仅使用其明显落后的相对趋势，不将其绝对数值视作精确校准。其余四组最终验证CAcc与全量差距为0.17～1.14个百分点。CTC的WER差距较大（验证0.5713，全量0.5325），也支持优先同时查看CAcc/CER。

## 产物与复现口径

固定数据清单：`configs/evaluation/urgent200_manifest.json`。200条、1546.24735秒，118条≤10秒、82条>10秒。验证统一CFM8步、CFG0.5、10秒窗口/1秒重叠；Native语义2步；各分支EMA、采样网格、幅度处理差异沿用各自记录，详见[验证协议](../docs/URGENT200_VALIDATION.md)。

所有路径以仓库根目录`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`为基准。36点来源为`runs/urgent200_validation/status_latest.json`中的逐请求输出；原始分数在各训练目录`validation_urgent200/update_XXXXXXXX/metrics_summary.json`、`metrics/urgent2026/urgent2026_per_utt.csv`。Native/CTC按stage1和stage2目录区分checkpoint，横轴为累计update。训练目录及配置见[补测登记](URGENT200_VALIDATION_20261201.md)。

最终完整URGENT输出：

| 系统 | 输出目录（均位于runs/） | checkpoint |
|---|---|---:|
| S3 clean GT | `inference_urgent26_s3_cfm60k_clean_gt_fixed_20261129` | EMA60k |
| LongCat clean GT | `inference_urgent26_normpeak10s_gt_longcat_60k_20261115` | EMA60k |
| LongCat noisy | `inference_urgent26_nonblind_longcat_noisy_cfm120k_20261118` | EMA120k |
| CTC canonical | `inference_urgent26_ctc_latent_cfm60k_20261130_retry2` | model60k |
| Native联合 | `inference_urgent26_native_latent_cfm60k_20261201` | model60k |

各最终输出的`eval_ascend/urgent2026/urgent2026_metrics.json`及`urgent2026_per_utt.csv`提供原始ASR分数和编辑数；`eval_ascend/_nisqa.csv`、`_dnsmos.csv`提供质量分数，排除Average行。ASR均OWSM v3.1 EBF、beam5、whisper_basic，CAcc=1−corpus CER。
