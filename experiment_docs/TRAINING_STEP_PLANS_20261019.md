# 统一训练 step 方案与帧预算（2026-10-19）

后续 canonical CFM 和 Transfusion 训练只使用下面两种双阶段方案。命令必须显式传
`--step-plan 20k_40k` 或 `--step-plan 30k_60k`；交互终端未传参数时会询问，VC
等非交互环境未传参数会直接报错，避免隐式选择。

这里的 Stage 2 步数表示新增 optimizer updates，配置中的 `max_updates` 表示累计
结束 update：例如 `30k_60k` 的 Stage 2 配置是 `schedule_start_update: 30000`、
`max_updates: 90000`。

## 参考预算

帧数按 canonical 动态组批上限计算：参考 8 NPU、每卡 76,800 Mel frames/update，
因此每个 update 的名义 global 上限是 `614,400` 帧。已有 duration index 的抽样估计为
每 update `580,364.1681818182` 个有效帧。完整登记在
[`configs/training_step_plans.yaml`](../configs/training_step_plans.yaml)。

| 方案 | 阶段 | 新增步数 | 累计结束 update | 名义帧数 | 估计有效帧数 |
| --- | --- | ---: | ---: | ---: | ---: |
| `20k_40k` | Stage 1 | 20,000 | 20,000 | 12,288,000,000 | 11,607,283,363.64 |
| `20k_40k` | Stage 2 | 40,000 | 60,000 | 24,576,000,000 | 23,214,566,727.27 |
| `20k_40k` | 合计 | 60,000 | 60,000 | 36,864,000,000 | 34,821,850,090.91 |
| `30k_60k` | Stage 1 | 30,000 | 30,000 | 18,432,000,000 | 17,410,925,045.45 |
| `30k_60k` | Stage 2 | 60,000 | 90,000 | 36,864,000,000 | 34,821,850,090.91 |
| `30k_60k` | 合计 | 90,000 | 90,000 | 55,296,000,000 | 52,232,775,136.36 |

历史 CFM 复现 90k 的有效帧记录约为 `52,232,775,136`，所以 `30k_60k` 与历史
总帧数相同量级；其名义上限为 `55,296,000,000` 帧，历史 SenSE 名义预算
`53,760,000,000` 帧，相差约 2.86%。最终训练仍以日志中的 `audio_frames` 或
`valid_frames` 为准。

## 不同卡数适配

表中帧数是固定的参考曝光量。若每卡帧上限仍为 `F`、实际 NPU 数为 `N`，阶段所需
的名义 update 数可按 `ceil(阶段名义帧数 / (N × F))` 计算；代码提供
`enhance_cfm.step_plans.updates_for_nominal_frames` 作为同一计算入口。若要保持
optimizer step 数不变，则保持 `N × F = 614,400`，并在启动记录中注明实际 world
size 和每卡帧上限。

训练入口现在默认强制这个等式：canonical step plan 与实际 global frames/update
不一致会在启动时失败。只有明确用于诊断或历史复现时，才可以传
`--allow-exposure-mismatch`；此类运行不能和 canonical 20k+40k/30k+60k 结果按
optimizer update 直接比较。

## 启动示例

Transfusion 双阶段控制器：

```bash
python scripts/train_transfusion_two_stage.py \
  --step-plan 30k_60k --num-processes 8 \
  --stage1-config configs/transfusion/qwen3_06b_prefix_stage1.yaml \
  --stage2-config configs/transfusion/qwen3_06b_prefix_stage2.yaml
```

CFM 入口：

```bash
bash runs/NEW_RUN/source/enhance_cfm/launch.sh runs/NEW_RUN \
  --step-plan 30k_60k
```

提交前仍需按 `AGENTS.md` 报告学习率、warmup、`cond_drop_prob`、world size、单卡
batch、初始化 checkpoint、目标步数和输出目录；训练阶段 `cfg_strength` 不适用。
