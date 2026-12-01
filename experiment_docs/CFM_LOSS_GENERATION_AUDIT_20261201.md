# CFM 训练 loss 与实际生成质量的差异审计

2026-12-01。仅核查当前源码、保存配置和既有日志/评测产物；没有修改模型、重训或重新生成音频。下面区分已证实的实现差异与尚未通过消融确定的影响，不能将静态审计当作性能归因实验。

## 日志确实接近

取三个模型 update 59501–60000 的逐步指标算术平均，仅比较 CFM 项，不把 Native 的 semantic CE 加进去。

| 模型 | CFM loss（含条件丢弃） | 带条件 CFM loss | 丢条件 CFM loss | 末步累计音频小时（日志） |
|---|---:|---:|---:|---:|
| S3 22 层 / 60k | 0.557799 | 0.484554 | 0.859552 | 101662.16 |
| Native latent 联合 / 60k | 0.559950 | 0.486713 | 0.854423 | 53056.24 |
| CTC canonical / 60k | 0.563531 | 0.490998 | 0.853627 | 101729.50 |

来源分别为：

- `../runs/cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111/metrics.jsonl`
- `../runs/native_latent_cfm_joint_20k40k/stage2/train_rank0.jsonl`
- `../runs/ctc_latent_cfm_20k40k_canonical_20261125/stage2/train_rank0.jsonl`

Native 最后 500 步 masked-token accuracy 平均 0.376409，semantic CE 平均 2.402410。此准确率只覆盖训练中被遮盖的 token，不能解释成两步完整生成准确率。

这些日志并非严格相同口径：S3 对有效 Mel 帧平均并进行跨 rank 帧数加权；Native/CTC 先逐条对有效帧平均，再对样本平均。累计时长也是各自日志的计数（S3 由 Mel 帧换算，连续模型按 waveform 秒数）；它们支持 Native 历史训练量约为 canonical 一半这一结论，不表示两种计数方法精确一致。

## Native 的已证实训推差异

1. `../enhance_joint_cfm/continuous_latent_cfm.py` 的 `encode_semantic_latent` 硬编码 `mask_ratio=0.5`，没有使用保存配置中的 semantic mask ratio schedule。`../enhance_dream/native_audio_dlm.py` 的 `pack_training_batch` 只替换被 mask 的 clean token，其余真实 token 保留可见。CFM 获取全部有效 target 位置的最后一层 hidden，其中包括真实 token 可见位置；即使只截 target 位置，双向注意力仍可利用其他 target 的真实 token。
2. `generate_from_audio` 推理从全部 target 被 mask 开始，两次填入预测 token 后，再做一次完整预测序列的 forward 取得 hidden。训练的“半遮盖真实序列 hidden”和推理的“完整预测序列 hidden”分布不同。普通 masked DLM 训练可以使用部分真实 token，但固定 50% 遮盖且将其 hidden 直接用于联合 CFM，未覆盖此实际推理状态。
3. `../enhance_joint_cfm/data.py` 的 `token_caps` 为 `ceil(seconds * 50 * 1.2) + 8`。Native 生成没有 EOS 截断，返回 caps 作为实际长度。因此 10 秒为 608 token；训练的 S3 长度约为 500。
4. 已有产物确认此长度差异：Native URGENT manifest 共 1469 个 chunk，其中 446 个正好 10 秒；例如 `fileid_10.flac` 的 240000 个 24kHz 样本对应 `semantic_tokens=608`。S3 train500 的 `clean_s3_shard0.json` 中 75 个完整 10 秒 chunk 都是 500 token。

这几项是实现差异的证据，并未量化各自造成多少 WER/NISQA 下降。不能仅凭这些代码读取断言它们解释全部退化。Native 的历史半帧预算也必须单独标注。

## CTC 与 S3 的比较还有哪些变量

- CTC 训练和推理都调用 `encode_ctc_latent`，输入为 noisy waveform，冻结 encoder 始终 eval；它没有 Native 的半遮盖 clean token 路径。不能把 Native 的诊断直接套到 CTC。
- 连续模型 `sample_mel` 使用均匀 Euler 8 步：`0, .125, .25, ... , 1`。S3 对照入口 `../scripts/infer_clean_s3_cfm.py` 明确使用 `sway_sampling_coef=-1`，网格为约 `0, .0192, .0761, .1685, .2929, .4444, .6173, .8049, 1`。两者都称“8 步”，但积分时间点不同。均匀 Euler 本身是合法求解方法；目前不是严格对齐的采样对照，是否导致主要性能下降仍需实测。
- S3 既有评测用 EMA；连续模型 `../enhance_joint_cfm/runtime.py` 加载 `payload['model']`，无 EMA。
- S3 的 `SenseFlowDecoder` 使用输出 RMS 匹配；连续模型当前推理直接输出声码器 waveform。该后处理不进入训练 loss，也尚未单独量化影响。
- 同分布 500 条中 S3 用 clean GT 语义，CTC 用 noisy 语义；不能据此单独排名 encoder 表征能力。

已完成的 [同分布/URGENT 结果与所有产物路径](CTC_TRAIN500_NATIVE_URGENT_20261201.md) 显示，CTC 在训练同分布 500 条上 NISQA 2.870，S3 clean GT 对照 4.034，因此 URGENT 的域偏移不能单独解释差距。上述比较变量尚未全部排除，不应据此认定 CTC 表征本身无效。

## 为什么当前 loss 不会直接暴露这些问题

CFM 训练在随机 t 构造 `x_t=(1-t)*noise+t*clean_mel`，预测 `clean_mel-noise` 的速度，取平均 MSE。真实采样从纯噪声开始，后续输入都是自己预测得到的状态；训练 MSE 没有直接测试这条完整 8 步轨迹。尤其不同模型在靠近纯噪声端的误差、误差方向或特定音素的误差可以不同，但全时刻、全 Mel 元素的平均值很接近。训练态输入含有的 clean 成分也使训练任务不等同于完全依赖外部语义重建。

现有 `../enhance_joint_cfm/train.py` 的 validation 仍调用同一个 forward，没有执行完整采样。固定 fixture 实际是训练来源的两条 2 秒音频、加固定 10dB 高斯噪声；不是独立留出集，不覆盖生产混合失真。forward 内的 t、flow noise 和 Native token mask 仍随机。它无法验证两步 DLM + 八步 CFM 的最终输出。

`fm_drop - fm_conditioned` 也不能独立证明语义被使用，因为当前 CFG 同时丢语义和 noisy Mel。

## 后续监控与归因建议（尚未执行）

1. 先用固定小集合、固定初始噪声，分别检查 Native 长度及真实生成 latent；对齐采样时间点，单独对比 8/32 步，避免一次改多个变量。训练条件与生成条件不一致不能仅靠增大采样步数解决。
2. 建立与训练语料隔离的固定验证集，覆盖 2/5/10 秒和生产失真。每 1000–2000 updates 真正跑部署推理，再记录 ASR CER/WER、NISQA/UTMOS 和固定试听样本到 TensorBoard；不以 URGENT 最终测试集反复选模型。
3. 同时记录固定 t 分档的 validation FM loss，尤其靠近纯噪声端；按有效帧统一 reduction，并区分条件保留/丢弃。Native 另测全 mask 起点的两步 token accuracy、生成长度。
4. 语义作用单独用“只打乱/清空语义，保持 noisy Mel 不变”检验，并结合完整生成。连续模型未用 null 语义+保留 noisy Mel 训练时，清空条件属于额外诊断，不能当作训练分布内指标。

训练 loss 可用于同实现、同输入约定下发现发散和观察优化进展；目前没有证据支持一个跨模型的 loss 阈值可以保证生成成功。当前缺少的是能早期暴露真实生成失败的验证，而非要求等到 60k 才知道效果。
