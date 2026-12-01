# Ascend NPU 音频前端

Dream-GSR 的 Ascend 路径把此前因复数幅值算子限制而搬到 CPU 的四类前端改成了共享的实数 STFT 实现，代码位于 `enhance_dream/npu_spectral.py`：

- 24 kHz → 16 kHz 使用 torchaudio 生成的固定 sinc kernel，在 NPU 上用 `unfold + matmul` 执行；
- Whisper/S3 使用 `torch.stft(return_complex=False)`，计算 `real² + imag²`，保留原始的最后帧裁剪、逐条音频峰值归一化和 Mel filter；
- BigVGAN 和 Dream Mel 条件使用原始的反射 padding、窗口、hop、幅度/功率定义和 log 处理；
- 固定的窗口和 Mel filter 只在初始化时由 CPU 构造并复制到 NPU，不会把 batch waveform 或特征复制回 CPU。

正式路径：

- `MelAcousticEncoder` 和 `WhisperSemanticEncoder` 在输入是 NPU 时使用该前端；
- `S3TokenizerTarget` 在 NPU 上提取 S3 log-Mel，再把 Mel 直接送入 NPU quantizer；
- `enhance_joint_cfm.spectral.SpectralFrontend` 复用同一实现；
- `scripts/train_sense_cfm_ascend.py` 默认使用 `NPUFrontendBatchProcessor`。旧的 `CPUFrontendBatchProcessor` 仅保留作显式 CPU 参考和调试路径。

Dream+DiT 基础路径也遵循同一放置规则：`MelAcousticEncoder` 的 real-STFT/Mel、
WavLM/Whisper 的重采样和 log-Mel、条件投影、Dream、WavTokenizer 的 Encodec
编码器/量化器都在目标 NPU。冻结的 WavLM/Whisper 在训练模式下固定为 eval；重采样
kernel 使用进程级缓存，避免每个 batch 在 CPU 重建。`train.py` 和
`scripts/infer_batch.py` 会分别写出 `device_audit.json` / `devices.json`，列出
主要子模块的参数和 buffer 设备；CPU 只保留音频读取、在线退化、元数据和写盘。

I/O、音频解码、随机退化、写盘和 DNSMOS/ASR 的 CPU 推理不属于模型频谱前端，不做不必要的设备迁移。

## 正确性检查

短测脚本为 `tests/test_npu_frontend_parity_smoke.py`。在 Ascend CFM 镜像、910B4 单卡上完成：

```text
job-179221276742971518626-chenguanyu
```

对 12000、16017、24191 个采样点的音频，CPU/NPU 最大绝对误差如下：

| 算子 | 最大绝对误差 |
| --- | ---: |
| 重采样 | 8.94e-8 |
| Whisper log-Mel | 6.32e-6 |
| S3 log-Mel | 6.32e-6 |
| BigVGAN Mel | 9.54e-7 |
| 通用 magnitude Mel（Vocos/Conformer） | 2.86e-6 |

三种长度的帧数、dtype、设备和有限值检查均通过。S3 token parity 任务 `job-179221258687266404356-chenguanyu` 在 2080 个 token 上通过，改造后的 NPU 前端与原 NPU token cache 全部一致；CPU/NPU 仍有约 1.54% 的离散 token 差异，这是既有 Ascend/CPU 数值差异，未把 CPU 结果误当成新的 NPU 基准。报告位于 `runs/token_parity_npu_frontend_20261017.json`。

集成测试 `job-179221211696555547275-chenguanyu` 在同一镜像的单卡上通过 `6 passed`，覆盖 Dream 条件编码、S3 NPU quantizer 和 Transfusion 变长前端。

SenSE 新批处理器的独立 NPU smoke `job-179221239524564935359-chenguanyu` 也通过，输出的 clean/noisy Mel、S3 code 和长度全部在 NPU，且结果有限。
