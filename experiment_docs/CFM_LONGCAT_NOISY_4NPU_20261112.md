# LongCat noisy-token CFM

旧任务 `job-179441233409621012167-chenguanyu` 错用 clean semantic token，已按用户要求停止并删除对应 runs 目录；其结果无效。旧任务累计 80k 配置也未匹配 8 卡 20k+40k 曝光量。

新任务：`job-179445443036041540967-chenguanyu`，单 VC task，4 NPU，自动分配节点。
镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
配置：`../configs/sense_cfm_ascend/emilia_longcat_noisy_official_22x1024_10s_40k80k_4npu.yaml`。
输出：`../runs/cfm_emilia_longcat_noisy_official_22x1024_10s_40k80k_4npu_20261112/`，训练日志为 `train.log`，指标为 `metrics.jsonl`，W&B offline 在 `wandb/`。

- clean 数据：Emilia OVRL > 3.4，recipe `configs/data/emilia_ovrl340_noise_full.yaml`，同原有合并噪声与退化策略。
- `semantic_source: noisy`：从 `pair['degraded']` 重采样 16 kHz，按官方约定乘 32767，冻结 LongCat tokenizer 提取 token；目标仍为 clean 24 kHz Mel，noisy Mel 条件保持不变。
- 冷启动，22 层，dim 1024，text dim 512；最长 10 秒随机截取、动态组批，每卡 76800 帧，最多 128 条，4 卡。
- Stage1 40000 步，Stage2 新增 80000 步，累计 120000；两阶段 nominal 帧曝光分别等于 8 卡 20000/40000 步。
- LR 7.5e-5 / 1.5e-5，warmup 5000 / 0，cond_drop_prob 0.2；训练 cfg_strength 不适用。推理配置保留 8 步、cfg_strength 0.5，未启动推理。
- 行为验证通过：调用实际 frontend，截获 tokenizer 输入，确认等于 noisy waveform ×32767，且不同于 clean waveform ×32767。该检查验证条件选择，不代表 tokenizer 的 CPU/NPU 数值复验。

初始提交状态：Pending；后续以调度器和训练日志为准。训练 snapshot 已包含修复后的 frontend、trainer 与 step plan。
