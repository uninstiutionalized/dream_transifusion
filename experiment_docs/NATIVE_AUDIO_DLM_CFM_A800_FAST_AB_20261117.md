# Native Audio DLM-CFM `a800_fast_path` A/B

本次是本地单机 8 卡 Ascend 910B4 的性能诊断，不改变正式训练配置。数据、模型、10 秒动态帧桶、`frames_per_rank=76800`、25 MB DDP bucket、fast semantic mask 和窗口大小均相同；唯一模型差异是 regular padded attention 对 `a800_fast_path=true` 的 TND/varlen attention。因为 CFM-only 目标有未参与当前 loss 的语义输出头，probe 使用显式 `--ddp-find-unused` 以保证多 update 对照有效。

配置基线现对应 `configs/transfusion/native_latent_cfm_cfm_only_20k40k_stage1.yaml`，候选临时配置为同一配置加：

```yaml
model:
  varlen_attention: true
  a800_fast_path: true
```

稳定 update wall time（包含同步、DDP、AdamW；首次 update 含编译/缓存）如下：

| 路径 | update 1 | update 2 | update 3 |
| --- | ---: | ---: | ---: |
| regular padded，`varlen_attention=false` | 5.475 s | **3.457 s** | **3.613 s** |
| `a800_fast_path=true`，TND/varlen | 7.023 s | 4.740 s | 4.142 s |

候选路径在两个稳定 update 上分别慢约 37% 和 15%。它带来的 packed index、长度同步和 TND 调度开销超过了省下的 padding 计算；这与固定最长 10 秒桶的 trace 结果一致。因此当前 Native 生产/探针路径继续使用 regular padded attention，`a800_fast_path` 仅保留为显式回退/诊断开关。

此次 A/B 没有发现数值异常：两个路径的第一步 FM loss 分别为 40.84834 和 40.84834，均完成三步并保持有限梯度。诊断脚本新增 `--ddp-find-unused`，只影响 probe，不改变正式 trainer。
