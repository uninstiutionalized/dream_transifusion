# Clean GT S3 与 CFM 训练 token 前端实测

2026-11-30，在本地物理 NPU7 完成 6 条 URGENT2026 clean、8 个窗口的真实前端比较。当前 GT 与训练路径共 2336 个有效 token，其中 2333 个相同，99.8716%；长度全部相同。没有发现大面积 token 错配。差异已隔离到重采样设备和切窗顺序，不能称两条生产路径逐位完全相同。

## 试听与主要结果

试听页面绝对路径：

`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/clean_gt_nisqa_examples_20261130/listen.html`

|音频|窗口数|有效 token 数|GT 与训练不同数|一致率|
|---|---:|---:|---:|---:|
|fileid_348|1|197|0|100%|
|fileid_984|2|683|2|99.7072%|
|fileid_296|1|179|0|100%|
|fileid_1|1|345|0|100%|
|fileid_205|2|735|1|99.8639%|
|fileid_409|1|197|0|100%|
|合计|8|2336|3|99.8716%|

348、296 是此前 NISQA 差距很大的短音频，GT token 与实际训练前端输出完全相同。因此这两条的差距不能归因于本次比较的 clean token 提取不同；不等于整个声学重建链路已排除问题。

## 实测方法

- 脚本：[compare_s3_gt_training_tokens.py](../scripts/compare_s3_gt_training_tokens.py)。没有运行 CFM 或声码器，也没有重新生成/评分试听页音频。
- GT：直接调用生产 `OracleTokens.oracle_codes` 和 `S3TokenizerTarget.encode_wav_with_lengths`，按当前已生成 GT 的窗口起点、有效样本数和宽度复跑。
- 训练：直接调用真实 `FileListSource.__getitem__` 与外部 SenSE 的完整 `PaperFrontend.__call__`，包括 clean Mel 和 S3 分支。只把随机裁剪位置固定成 GT 的对应位置。长音频尾窗使用其实际剩余长度；这用于比较相同内容，不模拟训练随机抽样概率。
- `FileListSource` 在原采样率 → 24k 后做整句 peak normalize，再裁剪、clamp；训练前端在 NPU 上将该 24k crop 重采样成 16k。GT 在 CPU 上先将整条 clean24 重采样成 16k，然后切窗。
- 不生成噪声：`degraded` 使用 clean 副本；实际训练的 clean-token 分支只读取 `pair['clean']`，噪声分支不参与 token 计算。
- 两条路径都使用同一个冻结 FP32 S3 v1 权重，避免重新加载引入变量。已核对生产 builder 的默认根目录与训练配置一致。量化编码器与训练 DSP 均在 NPU。
- 额外运行全部 8 个窗口组成的混合长度 batch，真实 frontend 负责特征提取、padding 和有效长度掩码；有效 token 与逐条处理全部一致。
- `audio_sources.py`、`audio_file_dataset.py`、`enhance_cfm/data.py` 与 20261111 训练 run 的源码快照 SHA256 一致。外部 `paper_frontend.py` 没有该 run 内的独立历史快照，本次运行并记录当前实际训练入口文件哈希，不能据此声明历史 CUDA 论文训练环境已逐位复现。

## 隔离结果

|比较|不同 token / 总数|结论|
|---|---:|---|
|GT 重跑 vs 已保存最新 GT|0 / 2336|完整复现本次检查的现有 GT token|
|GT vs 训练完整前端（逐条）|3 / 2336|99.8716% 一致|
|同一份 GT 16k 波形分别走两份 log-Mel 实现|0 / 2336|8 窗的 log-Mel 本身也逐元素相同|
|训练 NPU 重采样波形送入 GT tokenizer vs 训练前端|0 / 2336|统一重采样和切窗后完全一致|
|同一个 24k crop 的 CPU vs NPU 重采样|1 / 2336|205 尾窗位置 165 不同（0-based）|
|CPU 先切窗再重采样 vs 当前 GT 整句先重采样|2 / 2336|984 尾窗位置 1、180 不同|
|训练混合 batch vs 逐条|0 / 2336|本次 batch padding 没改变有效 token|

24k 输入归一化结果在全部 6 条上逐元素相同。CPU/NPU 24→16k 重采样的波形相对 L2 差异约 0.0116%–0.0125%，最大样本绝对差约 2.28e-4；量化后仅 1 个 token 改变。没有在本任务中进一步归因到具体低层卷积精度设置。整句重采样与裁剪后重采样会改变边界上下文；984 的差异来自此处。

fileid_1 的整句重采样长度因两次取整比 noisy 的 16k 长度多 1 个样本，GT 按 noisy 长度裁掉该样本；token 长度和 ID 均不变。没有将不同波形 shape 隐藏成零误差。

未修改生产前端或覆盖原结果。小样本结果不足以证明 1023 条完全无差异，也没有在本次重新评价那 3 个 token 差异的声学影响。

## 路径与运行记录

- 数据集：URGENT2026 track1 nonblind。noisy 固定目录 `/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
- clean 目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean/0`。
- 原 GT token/音频输出：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/inference_urgent26_s3_cfm60k_clean_gt_fixed_20261129`。
- 原 CFM checkpoint：`runs/cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111/model_60000.pt`（EMA60k）；配置同目录 `config.yaml`；原音频 CFM8 / CFG0.5 / token_and_noisy。这些权重本次未加载。
- 实际加载 tokenizer：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/s3tokenizer/speech_tokenizer_v1.onnx`，由官方 `s3tokenizer.load_model` 转为 PyTorch 模型并校验 SHA256。
- 实际训练前端：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/src/sense/model/paper_frontend.py`。
- 运行：本地 Docker，节点 `szaic-hpc-debug-0003`，物理 NPU7 → 容器 `npu:0`，1 卡，batch1 及 batch8。容器 `039aa90b9d57` / `ai_chenguanyu_cgy_s3_gt_training_parity_20261130`，退出码 0；无 VC job。
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。LR、warmup、cond_drop_prob、CFG、目标训练 update 均不适用（冻结前端诊断）；未做语言模型或流匹配采样。
- 输出绝对目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/s3_gt_training_token_parity_20261130`。
- `results.json` 保存逐窗所有 token ID、不同位置与波形/Mel 数值差异；`intermediates.pt` 保存真实中间张量；`console.log` 保存运行日志；`wandb_metrics.json` 是可导入 W&B 的结构化记录（未声称在线同步）。

容器内复现命令：`python -u scripts/compare_s3_gt_training_tokens.py --output runs/<新的诊断目录>`。脚本拒绝覆盖已有 `results.json`。
