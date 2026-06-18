## VCTK-GSR 时长对齐（已确认策略）

**发现**

数据集里存在两套时长体系，不能混用：

| 体系 | 目录 | 彼此关系 |
|---|---|---|
| 未 crop | `clean/`、clip、noise、reverb、`downsample-*`（非 cropped） | 824/824 帧级对齐 |
| 已 crop | `clean-cropped/`（204800 帧 ≈ 4.27s）、`downsample-*-cropped` | 824/824 对齐，但与 clip/noise/reverb **不对齐** |

- `crop.py` 只裁了 `clean` 和 downsample 系列；clip / noise / reverb **没有** cropped 版本。
- 26 条长 utterance：noisy 仍是全长，`clean-cropped` 被截断 → 用 `clean-cropped` 作 GT 时 clip/noise/reverb 会错位。
- `noiseanddownsample2k`：重采样导致 747/824 条与 `clean` 有 1–23 帧偏差，**唯一无法完全对齐的类型**。

**此前 `outputs/` 的问题**：用了 `clean-cropped` 作 eval GT，且降采样输入为 `*-cropped`，与非 cropped 的 clip/noise/reverb 混用，26 条 utterance 时长不一致。

**当前策略（推理 + eval 统一）**

- GT 参考：`datasets/VCTK-GSR-test/clean/`
- 降采样输入：`downsample-2k/4k/8k/16k`（**非** `*-cropped`）
- 其余失真：原目录名（clip、noise、reverb 等）
- `noiseanddownsample2k`：默认流程，不做额外对齐；指标解读时留意轻微时长偏差即可
- 9/10 失真类型与 `clean` 完全对齐；仅 `noiseanddownsample2k` 例外

**已执行**：按上述规范重跑 LLM+CFM（`outputs/`）与 Oracle CFM（`outputs_oracle_gt_token/`）；已删除旧的 `*-cropped` 输出子目录。

## TODO
* VCTK-GSR到底是一个公开的标准测试集还是VoiceBridge里面自己弄的？跟VoiceFixer里面的VCTK-GSR有啥区别？跟SenSE自己评测脚本里的VCTK-GSR又有什么关系？
* 要不测一下DNS5？
