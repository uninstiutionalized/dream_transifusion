# 流式模型频谱路径迁移至 NPU（2026-11-29）

**状态：已按用户要求撤回迁移。** 当前默认恢复 CPU 频谱/幅相/波形合成、NPU 网络的
此前已验证实现，继续保留 NPU 精确 GELU 修复。用户要求“别迁移了，就保持刚才的，
前端处理在 CPU 上就行了”。以下内容为迁移尝试的历史记录，不能作为当前默认配置。

恢复后 `adapters.py`、`dsp.py`、`mamba.py` 的 SHA256 与此前
`npu0123_20261129/rt_semamba_kd1/urgent10/config.json` 记录完全一致。
推理入口和验证脚本撤回本轮设备/随机数选项，保留先前的唯一实验名修复。
本轮源码快照在 `npu_dsp_20261129/withdrawn_source/`，探针和波形结果保留作排查记录；
撤回状态记录在 `npu_dsp_verified_20261129/withdrawal.json`。

本次只修改 `gse_baseline/streaming/` 的 100 ms 增量路径。保留历史 10 s/2 s 推理、
2026-11-29 的 CPU DSP + NPU 网络结果与 CPU 参考输出。

## 设备分工依据

上游 RT-SEMamba `inference.py` 在 `noisy_wav.to(device)` 后构造同设备的
`StreamingSTFT/StreamingISTFT`；Real-time RE-USE `online_inference.py` 也先将波形
送到 CUDA，再调用 `mag_phase_stft` 和 `mag_phase_istft`。
Stream.FM 的 `sgmse/feature_extractors.py` 使用模型设备上的窗口及 STFT/ISTFT。
因此频谱与幅相不是必须保留在 CPU 的 I/O。

迁移后，实数幅相运算、网络、逆 FFT、OLA 加窗/归一化使用所选 NPU。
Stream.FM 的正向 FFT 也使用 NPU；RT-SEMamba/RE-USE 的正向 FFT 保留 CPU，
具体数值原因见下文。音频解码、文件写入、NumPy 接口、下混、soxr HQ 有状态重采样和
统计/日志保留 CPU。每包传入新增样本，输出时每包回传一次，不逐帧搬回波形。
RT-SEMamba/RE-USE 每帧将 CPU FFT 的结果传到 NPU。
窗函数在 CPU 创建一次后传入 NPU；不会每帧重新构造。

## 算子证据

输出根（相对项目根）：
`gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu_dsp_20261129/`。

- `operator_probe.json`：FFT 长度 320/400/512，NPU rFFT、irFFT、
  view_as_real/view_as_complex 均成功；rFFT 最大绝对误差不超过 9.54e-7，
  irFFT 不超过 5.96e-8。
- `complex_abs` 确认报 `aclnnAbs` 不支持 `DT_COMPLEX64`。
  使用实数 `sqrt(real² + imag²)`，最大误差不超过 4.77e-7。
- 相位使用实数 atan2，重建使用 cos/sin 与 view_as_complex。
  保留 Stream.FM 的相位 epsilon、官方压缩幂、窗和归一化。
- `dsp_invariants.json`：15 组不同 FFT/输入长度的 NPU 恒等重建、修改后频谱的
  合成与 CPU ISTFT 对照，以及流式重采样分包不变性通过。
  单样本、短于窗口、尾包和 EOF reflection 均覆盖。
- 先前已确认的 RT-SEMamba NPU GELU 精度修复继续生效。

## 验证任务

本地容器 `6fe9680821f1`，节点 `szaic-hpc-debug-0003`，镜像
`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`。
没有提交 VC。物理卡 0/1/2/3 分别为 Stream.FM、实时 RE-USE、RT-SEMamba KD1/KD8。
容器启动 shell PID 分别为 22894、22908、22922、22936。

参数：batch=1、FP32、HF32 关闭、每包 100 ms；学习率、warmup、cond_drop_prob、
cfg_strength 和训练目标步数均不适用。checkpoint 与
[前次验证](GSE_STREAMING_100MS_20261128.md) 相同，具体绝对路径及 SHA256
由每个新输出目录的 `config.json` 保存。Stream.FM 保持 predictor + Euler 5 步，
sigma=0.05；实时 RE-USE exit=12/lookahead=0。

数据使用固定 URGENT2026 nonblind 目录：
`/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/urgent2026_test/track1/nonblind_test_noisy`。
本轮选 `manifests/urgent10.json` 的前 5 条（完整原音频，不裁剪），
加全部 4 条边界输入，另运行模型分包、reset、未来隔离、官方前向/前端验证。
子目录仍沿用验证脚本的 `urgent10/` 命名，但 `num_files` 明确为 5，不能称为全 10 条验证。

Stream.FM 的同噪声 CPU/NPU 对照显式传 `--noise-device cpu`：仅随机输入在 CPU
使用相同生成器准备。一般推理默认 `--noise-device model`，随机数也在模型设备生成。
不同设备的随机数序列不能假定相同，不能用不同噪声的两个输出检验算子精度。

波形门限沿用 NRMSE≤1e-3、RMSE≤1e-4、max_abs≤1e-2，使用 FLOAT WAV，
不裁剪或放宽容差。各模型状态记录于 `status.txt`；数值见
`cpu_npu_parity.json`、`edges_cpu_npu_parity.json`、`invariants.json`。
每次推理包含独立 `wandb_metrics.json`（可导入，未宣称已在线同步）。

## 完整波形发现的 FFT 相位问题

初版全部使用 NPU FFT 后，尽管频谱绝对误差很小，RT-SEMamba KD1/KD8 和
RE-USE 的真实音频波形没有通过原有门限。`npu_dsp_20261129/report.json` 保留了
首轮失败的逐音频误差；部分任务被主动停止以修复，不是完成的评测。

`phase_diagnostic.json` 表明 DC/Nyquist 本应精确为零的虚部存在极小负残差。
例如 RE-USE FFT bin160 的 CPU 结果 `[-6.8903e-5, 0]`，NPU 为
`[-6.8918e-5, -3.9744e-16]`，原始相位因此从 +π 翻成 −π。
输入直接含原始相位的网络看到了 2π 差异；只验证圆周相位误差会漏掉此问题。
现已对实信号 FFT 的 DC/Nyquist 虚部精确置零，并增加官方前端的原始相位检查。

`phase_after_endpoint_fix.json` 进一步显示，RE-USE 的 center=True 反射首帧在其他
频点也出现近乎纯实数的结果，CPU/NPU 舍入虚部可能异号，仍造成 ±π 分支差异。
修复端点后的 fileid_664，RE-USE 波形 NRMSE 仍为 0.02862，未达 0.001 门限；
RT-SEMamba KD1 同条降至 0.0002765，已通过。
不能将 CPU 和 NPU 同时改成任意相位截断来掩盖差异，故 RE-USE 仅保留 CPU 正向 FFT。
其幅相压缩、网络、反压缩、逆 FFT 和 OLA 仍移至 NPU。

第二轮输出：`gse_baseline/runs/gse_baseline_urgent_streaming_100ms/npu_dsp_verified_20261129/`，
本地容器 shell PID 33701/33715/33730/33744（卡 0/1/2/3）。参数、官方权重、
五条 URGENT 原音频及四条边界输入不变，继续使用原始门限。
第二轮中 RT-SEMamba KD1/KD8 的 5 条真实音频均通过，但 KD1 的脉冲输入仍未通过：
NRMSE=0.30949、RMSE=8.68e-4、max_abs=0.05387。
这说明仅修复端点不能保证原始相位条件模型在所有边界输入上的 CPU/NPU 一致性。
两组 RT 的此版输出已保留于 `npu_dsp_endpoint_attempt_20261129/`；
正向 FFT 也改为 CPU，其余 DSP 仍在 NPU。此处回退有波形精度依据，
不宣称 NPU 不支持 FFT，也不宣称所有 FFT 小误差都是硬件 bug。

最终 RT 验证仍写入 `npu_dsp_verified_20261129/`，新 shell PID 为 41205/41221
（卡 2/3）。Stream.FM、RE-USE 的第二轮路径无需修改。
此处为撤回前的复验安排；当前已撤回迁移，停止继续测试。旧 CPU DSP 的 RTF
仍用于原实现，本次迁移结果仅保留为历史诊断。

原始相位检查的参考必须是相同布局的逐帧 CPU rFFT。补充检查时曾直接与整段
`torch.stft` 的相位数值比较，RE-USE 失败；即使两端都是 CPU，这两种 FFT 布局
在反射首帧的近实数频点也可能选出相反的 ±π 分支。失败日志保留在
`realtime_reuse/whole_stft_raw_phase_reference_failure.log`。
当前同时记录：官方整段前端的复数特征/圆周相位误差、CPU 整段与 CPU 逐帧的
原始相位差，以及 NPU 与同布局 CPU 逐帧的原始相位误差。
完整波形门限始终比较此前保留的 CPU 流式输出，没有改参考音频、做裁剪或放宽门限。
因此本记录证明本次设备迁移与既有 CPU 增量路径一致，不声称不同 FFT 布局下的
原始相位数值逐位相同。
