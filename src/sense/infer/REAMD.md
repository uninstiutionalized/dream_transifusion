# SenSE 推理指南

模型权重：[ASLP-lab/SenSE](https://huggingface.co/ASLP-lab/SenSE)。本地在线训练与当前
实验记录见 [CFM 训练指南](../../../docs/cfm_paper_online.md)，历史验证见
[验证记录](../../../docs/cfm_validation.md)。

## 通用默认值

默认值集中在 [`sense/inference_defaults.py`](../inference_defaults.py)，来源为
[论文 §4.2 和附录 B.7](https://arxiv.org/abs/2509.24708)。单文件、批量入口以及
`enhance_waveform_chunked`、`infer_batch_process` 和 `CFM.sample` 共用采样默认值。

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `--cfg_strength` | 0.5 | 设为 0 可关闭 CFG |
| `--nfestep` | 8 | Euler 积分步数，沿用项目的 NFE 参数命名 |
| `--odemethod` | euler | 实际传入 CFM ODE solver |
| `--swaysampling` | -1 | 设为 0 可使用均匀时间网格 |
| `--seed` | 0 | 单文件入口也可从 TOML 读取 seed；CLI 优先 |
| `--save_sample_rate` | 24000 | 与论文指标比较时显式设为 16000 |
| `--window_seconds` | 10 | 本地滑窗策略，不是论文规定 |
| `--hop_seconds` | 9 | 相邻窗口重叠约 1 秒，交叉淡化拼接 |

直接调用 `CFM.sample` 时 `seed` 仍默认为 `None`，需要显式传 `seed=0` 才固定初始噪声。
开启 CFG 时，每个积分步分别计算条件和无条件速度，因此 8 个 Euler 步对应 16 次
Transformer 前向；不要再把 `--nfestep` 除以二。

显式命令行参数覆盖默认值，例如 `--nfestep 32 --cfg_strength 0.0`。采样参数从 CLI
读取，当前不从单文件入口的 TOML 覆盖；TOML 主要保存模型、音频路径、seed 和窗口设置。
旧实验脚本显式设置的参数继续生效。

## CFG 条件

训练 CFM 使用 **clean speech 经冻结 S3 tokenizer 提取的 GT token**；推理使用
SASLM 从退化语音预测的 token。有参考语音时，额外拼接参考音频的 token 和 Mel。

论文配方对应的作者代码用 `cond_drop_prob=0.2` 和 `audio_drop_prob=0.5` 训练：
20% 整路丢弃所有条件，40% 只丢弃 clean 上下文，40% 保留三种条件。两路音频还分别
应用时间遮盖。精确丢弃概率来源于公开代码，论文并未逐项写明。

推理公式为 `v = v_cond + cfg_strength * (v_cond - v_uncond)`。CFG 强度是推理参数，
与训练时的条件丢弃概率不同。无参考语音的推理可以继续使用 CFG。

对于 [strict enhancement 微调](../../../docs/cfm_enhancement_finetune.md)中完全没有
训练无条件分支的 checkpoint，必须显式传 `--cfg_strength 0.0`，Python API 同样如此。
不能根据是否提供参考音频来决定该模型是否适合 CFG，应查看其训练配置。

## 单文件推理

通用推理例子沿用项目原有 CUDA 环境；Ascend 训练配置和已验证范围见训练指南。
权重和输入文件路径需要替换为实际文件。BigVGAN 准备方法见
[vocoder 指南](../model/vocoder/README.md)。

```bash
python -m sense.infer.infer \
  --config infer_config.toml \
  --llm_model SenSE_LLM_Base --llm_ckpt_file /path/to/llm.pt \
  --fm_model SenSE_CFM_Base --fm_ckpt_file /path/to/cfm.pt \
  --noisy_audio /path/to/degraded.wav --no_ref_audio \
  --load_vocoder_from_local --vocoder_name bigvgan \
  --nfestep 8 --cfg_strength 0.5 --swaysampling -1 --seed 0 \
  --output_dir outputs --output_file enhanced.wav --save_sample_rate 16000
```

使用参考音频时，去掉 `--no_ref_audio` 并传 `--ref_audio /path/to/reference.wav`。
本地 BigVGAN 权重的默认位置是
`src/sense/checkpoints/bigvgan_v2_24khz_100band_256x/bigvgan_generator.pt`。

两个主要入口 `infer.py` 和 `eval_infer_batch.py` 已自动支持长音频滑窗：每个窗口完成
SASLM 预测和 CFM 增强，尾窗允许变短，输出对齐到输入时长；窗口种子为 `seed + 窗口序号`。
`--disable_chunking` 可关闭滑窗，但参考音频与待增强片段的总长度应遵守模型约 30 秒
的使用范围。10 秒窗口、9 秒 hop 属于本地适配，不应作为论文原始评测协议来报告。

## 批量推理

```bash
accelerate launch -m sense.eval.eval_infer_batch \
  --llm_model SenSE_LLM_Base --llm_ckpt_file /path/to/llm.pt \
  --fm_model SenSE_CFM_Base --fm_ckpt_file /path/to/cfm.pt \
  --testset custom --test_dir /path/to/degraded --no_ref_audio \
  --exp_name cfm_paper --output_dir outputs/cfm_paper \
  --nfestep 8 --cfg_strength 0.5 --swaysampling -1 --seed 0 \
  --save_sample_rate 16000
```

参考模式传入 `--prompt_dir /path/to/reference`，并去掉 `--no_ref_audio`；参考文件与
退化文件需同名对应。检查 `CFM` checkpoint 与所选 `--fm_model` 的结构是否一致。
Base 在线训练权重对应 `SenSE_CFM_Base` 推理结构，而不是将训练用的在线 YAML 当作
推理架构配置。

## 当前在线训练 checkpoint

训练输出的 `model_<update>.pt` 含模型、EMA、优化器和 RNG，`model_last.pt` 指向最近
保存的权重。通用推理加载器默认读取 EMA。需要较小的独立推理文件时：

```bash
python scripts/export_cfm_infer_ckpt.py \
  runs/cfm_emilia_4x_8npu_20261008/model_last.pt \
  outputs/cfm_emilia_ema.safetensors
```

需等首个 checkpoint 实际写入后再执行。SASLM 权重仍单独通过 `--llm_ckpt_file` 指定，
独立训练 CFM 不会同时训练 SASLM。GT/oracle token 推理只用于隔离检查 CFM，不等同于
完整增强系统的 SASLM 预测 token 评测。

## Whisper FP16 LayerNorm 兼容性

若使用的 Whisper 版本在 FP16 推理时报 LayerNorm dtype mismatch，可在其
`whisper/model.py` 的 `LayerNorm.forward` 保持 FP32 归一化再转回输入 dtype：

```python
def forward(self, x):
    return F.layer_norm(
        x.float(), self.normalized_shape,
        self.weight.float() if self.weight is not None else None,
        self.bias.float() if self.bias is not None else None,
        self.eps,
    ).type(x.dtype)
```

只在实际出现该兼容性错误时处理；本说明不意味着每个环境都需要修改 Whisper。
