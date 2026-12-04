# G2P＋CFM 训练接入（2026-12-03）

按用户要求把Melo音素方案命名为`g2p`，删除早期自定义前端配置
`configs/phonemes/frontend.yaml`，前端策略统一到[configs/phonemes/g2p.yaml](../configs/phonemes/g2p.yaml)。
其他S3、LongCat、Native、CTC模型配置未删除或覆盖。

正式训练配置：[g2p_22x1024_10s_20k40k_8npu.yaml](../configs/sense_cfm_ascend/g2p_22x1024_10s_20k40k_8npu.yaml)。
完整参数/数据准备/启动入口见[G2P训练说明](../docs/G2P_CFM_TRAINING.md)。
这是源码和配置接入，**没有启动8卡正式训练，也没有新的VC job**。
全量Emilia训练缓存尚未生成；启动入口会在分配模型内存前拒绝缺失缓存。

## 改动

- 原 `enhance_cfm.train` 新增 `semantic_tokenizer.type=g2p`，沿用两阶段训练循环和FrameSampler。
- `G2PTextEmbedding` 只替换语义查表入口；音素/声调/语言embedding、null和原ConvNeXt均可训练。
- `G2PPairs` 只读完整≤10s音频及其缓存音素，保留原CFM规范化和退化器，另一侧始终noisy Mel。
- CFG训练与推理均丢两种条件；checkpoint保存恢复包含三张embedding及EMA。
- 每10k checkpoint继续发布真实生成验证，G2P用整句oracle转录，单独记录与10s切块的协议差异。
- W&B按用户要求关闭；TensorBoard每100步，JSONL每步；缺TensorBoard依赖显式报错。

## 验证证据

项目根：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr`。

| 检查 | 结果 | 相对项目根路径 |
|---|---|---|
| G2P真实CFM训练链路测试 | 5 passed | `runs/melotts_phonemes_20261203/g2p_training_tests_v3.log` |
| 共享采样/两阶段预算/固定验证回归 | 20 passed | `runs/melotts_phonemes_20261203/g2p_shared_regression.log` |
| URGENT200整句音素缓存 | 200/200成功 | `runs/g2p_urgent200/phonemes.json` |
| 验证缓存准备日志 | 完成 | `runs/melotts_phonemes_20261203/g2p_validation_prepare.log` |

5项集成测试包含：完整波形与音素配对、原批量Mel与单句Mel对比、
诊断缓存/篡改缓存/验证样本/过长文本拒绝、AdamW更新三张embedding、model/EMA保存恢复，
以及独立验证进程加载训练EMA后的预测一致性和8步CFG采样。使用小型64维/2层CPU DiT，
损失和前向使用真实CFM实现；**不是22层8卡吞吐/OOM验证**。
训练与验证分别使用既有训练SenSE和仓库内推理SenSE，跨进程检查权重兼容。
纯音测试的近静音Mel频带中，log会放大约1e-8量级FP32误差；前端对比在还原后的
线性Mel幅度上使用`atol=3e-8, rtol=2e-5`，不以增大所有log频带容差掩盖差异。

CPU测试在现有容器`6fe9680821f1`中进行，镜像为
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`；
小测试用随机初始化、AdamW lr7.5e-5、无warmup、2个更新；条件保留/丢弃分别强制0和1验证，
采样8步、CFG0.5。未申请NPU，没有正式训练输出目录/checkpoint或音频质量指标。
测试临时checkpoint在pytest临时目录，不是可用模型结果。

正式配置仍是8卡、每卡76800帧、随机初始化、22层、20k＋40k，lr7.5e-5→1.5e-5，
warmup5000→0，cond_drop_prob0.2。最终训练条数和有效音频小时数须等待全量G2P缓存统计。
