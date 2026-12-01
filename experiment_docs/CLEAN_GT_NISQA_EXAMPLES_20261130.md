# Clean GT 与 Dream 两步的 NISQA 大差距样例

后续已完成 [GT 与真实训练前端的 token 实测](S3_GT_TRAINING_TOKEN_PARITY_20261130.md)：6 条音频共 2336 个 token 一致率 99.8716%，本页 348/296 与训练路径完全一致；984 尾窗有 2 个 token 受截取/重采样顺序影响。下文“没有新增数值测试”描述的是本页最初构建时的状态，详见后续记录。

已从同一 URGENT2026 track1 nonblind 1023 条结果中，按两套 CFM 的平均 `Dream NISQA − 最新 Clean GT NISQA` 降序选出 3 条。使用最新幅度修正的论文 GT 和最新 fresh-token 自训 GT；没有重新推理、评分、重采样或归一化。属于极端样例，不能替代全量均值。

## 试听与分数

- [自包含试听页面](../runs/clean_gt_nisqa_examples_20261130/listen.html)：2026-11-30 按用户要求改为深色论文模型专页，每条仅显示 4 路音频（原始 GT、Noisy、论文 Clean GT token 重建、论文 Dream 两步），共 12 个播放器；支持同时间点切换、从头播放、暂停全部和单条下载。保留原先 3 条样例，卡片内提供真实音频波形、论文 NISQA 与 ASR。下载 HTML 后可离线打开。
- 服务器在线预览：已在 `szaic-hpc-debug-0003` 启动仅监听 `127.0.0.1:8769` 的静态服务，目录仅为本次试听目录。VS Code Remote 的“端口 / Ports”转发 **8769** 后打开 `http://127.0.0.1:8769/listen.html`（若本地端口不同，使用 VS Code 显示的端口）。服务信息见输出目录 `preview_server.json`；启动时已核验 HTTP 200、响应与 HTML 文件逐字节一致。
- [完整下载包](../runs/clean_gt_nisqa_examples_20261130/listening_examples.zip)：页面、18 个原始音频副本、token、ASR 文本、指标与来源。
- 绝对目录：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/clean_gt_nisqa_examples_20261130`。
- 每条目录中的 `clean.flac` 是原始参考，`noisy.flac` 是输入，`paper_gt.wav` / `paper_dream.wav` 是论文模型两种输出，`self_gt.wav` / `self_dream.wav` 是自训模型两种输出。
- 注意：“Clean GT token 输出”是 CFM 生成的波形，并不是原始 clean 波形。

| ID | 时长 | 论文 GT | 论文 Dream2 | 差值 | 自训 GT | 自训 Dream2 | 差值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| fileid_348 | 3.937s | 2.570 | 5.131 | +2.561 | 1.919 | 4.577 | +2.658 |
| fileid_984 | 12.660s | 2.236 | 4.122 | +1.886 | 1.401 | 4.610 | +3.209 |
| fileid_296 | 3.570s | 1.315 | 4.775 | +3.460 | 3.092 | 4.689 | +1.596 |

NISQA 为回归输出，逐条可能略超过 5，表中保留原始预测，不截断。348 和 296 的参考文本均为 `Kids are talking by the door`，是不同测试音频，不是三个不同句子。984 为西班牙语，页面显示参考文本及论文模型的两种 ASR 假设；原有完整四组记录仍保留在 `details.json`。

## Clean token 使用检查

本次静态调用链和保存产物检查未发现取错文件、token ID 偏移或跨窗错位的证据；这不等于已找到感知分数差距的成因。

1. `scripts/infer_urgent_gt_token_cfm_4npu.py` 的 `OracleTokens` 从同 ID clean 路径提取 S3 v1，并在 `restore_codes` 的 oracle 分支直接返回 `[B,L]` code；不会把 ID 当作 Dream 词表 ID，也不会再执行两轮掩码生成。manifest 中 `steps=2` 是共享入口字段，在 oracle 分支不代表执行 Dream。
2. clean 路径为 mono → 24k → 全句 peak normalize → 16k → 同 noisy 窗口的 S3；自训 `Pairs`/`AudioFileDataset` 同样在 24k 归一化，`PaperFrontend` 将 clean 重采样到 16k，使用 `speech_tokenizer_v1` 的 128-bin log-Mel/quantize。前端两份实现和重采样位置并非逐算子相同，本次没有新增 CPU/NPU 数值一致性测试，不能将源码公式核对表述成数值等价已证明。
3. 三条在论文 GT 与自训 GT 中的保存 token 完全相同；ID 均在 0..4095。348 为 197 token，296 为 179 token，984 两窗为 500/183 token。GT 与自训 Dream 保存的窗口起点、有效长度、token 数完全相同，四组 manifest 的输入/输出长度、窗口数和 restore_mode 一致。
4. `SenseFlowDecoder._cfm_text_tokens` 保留有效 ID，只将 batch padding 设为 −1；`TextEmbedding` 统一加一次 1 以保留 embedding 0 作 filler。未看到 GT 单独重复加 1、重复 token 或启用 shuffle/random 的路径。
5. 当前两模型均沿用 `prefix_pad`：S3 约 50Hz，Mel 93.75Hz，token embedding 放在序列前部，其余位置补零。这是对应训练、Dream 和 GT 共同使用的既有实现，不是这次 GT 单独改成了另一种插值/排列规则；不能仅凭帧率不同归因此次 GT 差距。
6. GT 只替换 semantic 条件；CFM 仍取 noisy Mel，`no_token=False`、`no_ref_audio=True`，CFM 8 步；两组各自的 GT/Dream CFG 定义一致。论文模型为 `token_only`，自训模型为 `token_and_noisy`，strength 均 0.5。
7. 三条四种输出均有限值、无 PCM16 饱和样本。348 和 296 的四种输出各自 RMS 相同到六位小数，且都未切块；因此这些例子不能用长音频拼接或导出削波简单解释。

ASR 对 348、296 的四种输出均恢复了参考句子（仅大小写/标点差别）。NISQA 子项中连续性与音色差距较突出，例如论文版 296 的 discontinuity 为 GT 2.846 / Dream 4.625；自训版 348 为 2.846 / 4.480。这是评分器给出的线索，不是已人工听辨确认的听感或根因。

## 来源与复现

- 构建入口：[build_clean_gt_nisqa_examples.py](../scripts/build_clean_gt_nisqa_examples.py)。
- 论文页面渲染：[clean_gt_listen_page.py](../scripts/clean_gt_listen_page.py) 与 [HTML 模板](../scripts/templates/clean_gt_listen.html)。模板/CSS/JS 和 12 路音频均内嵌到最终 `listen.html`，不需要联网加载字体或资源。
- noisy：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
- clean：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_with_label/simulation_non_blind/clean/0`。
- 论文 checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/gse_baseline/SenSE/ckpts/SenSE_CFM_Base_clean24k_enhancement_ft/model_last_9000step_infer.safetensors`；配置 `SenSE/src/sense/configs/SenSE_CFM_Enhancement_FT.yaml`，见 [论文 GT 记录](TIMUSE_PAPER_GT_S3_RAW_GAIN_20261129.md)。
- 自训 checkpoint：`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/dream-gsr/runs/cfm_emilia_s3_merged_noise_22x1024_10s_20k40k_8npu_20261111/model_60000.pt`，EMA；训练配置 `configs/sense_cfm_ascend/emilia_s3_merged_noise_22x1024_10s_20k40k_8npu.yaml`，推理配置 `runs/gt_s3_cfm_inference_20261115.yaml`。见 [自训 GT 记录](S3_CFM60K_CLEAN_GT_FIXED_20261129.md)。
- 两种 Dream 输出使用同一 Dream150k checkpoint，2 步；原始论文 Dream 音频是在 CUDA 生成，其余三组在 NPU 生成。不是四组同环境新跑的受控实验。
- `examples.json` 保存全部绝对来源路径、逐条 NISQA 子项、原始 ASR 文本、manifests、SHA256、音频统计及 token 核查。
- `rankings.json` 保存 1023 条完整排序，`fileid_*/details.json` 保存单条详情；NISQA 原始 CSV 路径在 `examples.json.metric_paths`。
- 分析记录：`wandb_analysis_metrics.json`；可导入结构化指标。本次仅分析已有结果，LR/warmup/cond_drop_prob/采样 CFG 不适用；未启动新推理或评分作业。
- 验证：归档中的 18 个副本逐文件 SHA256 与来源一致；当前论文页面 12 个内嵌音频均与原始来源逐字节相同，不含自训组播放器/指标；JavaScript 语法检查通过，在线 HTTP 响应和 ZIP 内页面均与新 HTML 一致。四组历史评分表均核对 1023 个唯一 ID。
