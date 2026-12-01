# LongCat semantic Dream LoRA Stage 1（8 NPU，音频量等效）

## 状态

- 正式任务：`job-179424430068478134931-chenguanyu`
- VC task：`job-179424430068478134931-chenguanyu-master-0`
- 节点：`szaic-mlops-npu-0006`
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`
- 启动时间：2026-11-10
- 目标：37,500 optimizer steps
- 最近确认：已进入 step 10，loss 约 14.24，`nf=0`

## 训练配置

- 配置：`configs/train_longcat_semantic_dlm_stage1_8npu_dataequiv.yaml`
- 输出：`runs/train_longcat_semantic_dlm_stage1_8npu_dataequiv_20261110`
- 初始化 Dream：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/models/Dream-v0-Instruct-7B`
- LongCat encoder：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec/ckpts/LongCatAudioCodec_encoder.pt`
- 数据：Emilia OVRL>3.4 canonical packed 清单，`configs/data/emilia_ovrl340_noise_full.yaml`
- 数据管线：16 kHz，最长 10 秒，边界 `[3, 4.5, 6, 7.5, 9, 10]` 秒的变长分桶
- LongCat semantic：16.6667 token/s，8192 codebook
- 每卡 batch 2，梯度累积 2，8 卡 global batch 32
- LR `5e-5`，warmup `1000`，cosine；`condition_dropout=0.05`，`prompt_dropout=0.1`
- Dream LoRA：rank 64，alpha 128，dropout 0.05，`all-linear`
- W&B：本次通过 `--report-to none` 关闭，使用本地日志和 checkpoint

## 启动验证

单卡真实数据 smoke：`job-179424372315190838446-chenguanyu`。LongCat encoder、统一分桶、Dream LoRA、NPU 前向/反向均通过；1 step loss 14.3321，非有限 logits 为 0，并写入临时 checkpoint。

## 步数折算

历史 Stage 1 参考暴露量约为 `100,000 × 32 × 3 = 9.6M` 音频秒。当前统一管线截断后平均约 8.007 秒/条，global batch 32，故使用 `9.6M / (32 × 8.007) ≈ 37,500` steps。
