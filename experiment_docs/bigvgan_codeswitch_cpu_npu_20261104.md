# CodeSwitch BigVGAN CPU/NPU 对照（2026-11-04）

## 目的

验证 CodeSwitch 中重构后 Qwen 评测 `en_word_error_rate=1.0` 的样例，使用同一份 CPU BigVGAN Mel，分别经过 CPU/NPU BigVGAN，排除 Mel 前端差异并定位 364 帧异常。

## 实验

- 输入：`runs/codeswitch_asru2019_timuse/gsr_clean/`
- WER 清单：`runs/codeswitch_asru2019_timuse/qwen_gsr_clean_asr/codeswitch_per_utt.csv`
- 声码器：`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/bigvgan_v2_24khz_100band_256x`
- 配置：24 kHz，100 Mel，`hop_length=256`，`win_length=n_fft=1024`，`use_cuda_kernel=False`
- 镜像：`hub.szaic.com/sjtu/sjtu_chenguanyu-dream-gsr:ascend-cfm-cann8.2-torch2.6`
- 任务：`job-179377739723321304872-chenguanyu`（非 364 样例）
- 任务：`job-179377897732322703944-chenguanyu`（真实 364 帧样例）
- 节点：`szaic-mlops-npu-0008`，单 NPU

## 真实 WER=1.0、364 帧样例

五条样例都使用同一份 CPU Mel；CPU/NPU 输出 shape 均为 `[1, 1, 93184]`。

| 音频 | GT | CPU/NPU max abs | mean abs |
|---|---|---:|---:|
| `ASRU-CS-TEST-09544.wav` | 今天的 DOLLAR 和 和安湖小记 | 0.3613 | 0.0340 |
| `ASRU-CS-TEST-10169.wav` | 也祝福你永远幸福额 GRAZE | 0.8238 | 0.0828 |
| `ASRU-CS-TEST-04298.wav` | ROOTS 日本东京都港区六本木 | 0.5481 | 0.0517 |
| `ASRU-CS-TEST-12309.wav` | 伦敦的 DUKE'S BAR 的调酒师是意大利人 | 0.3638 | 0.0265 |
| `ASRU-CS-TEST-04704.wav` | 首尔哪里有 LAP 我想去买同款 | 0.3846 | 0.0383 |

这五条的 CPU/NPU 输出都有明显差异，而且对应 WAV 的 Mel 都是 364 帧。对照的 WER=1.0 但 338–343 帧样例（02247、02796、03710、08934、14730）最大误差为 0.0079–0.0596，平均误差均小于 `3.4e-4`。

## 算子定位

- 早期的小通道/小张量测试中 `F.pad` 一致，但覆盖真实 stage2 形状 `[1,192,23296]` 后，NPU `F.pad(..., mode="replicate")` 已直接错误：输出 `[1,192,23307]` 中约 99.2% 元素误差超过 `1e-2`，而新增左右边界值本身是正确的，中间原始数据被改写。
- 固定随机 Mel 为 364 帧时，BigVGAN `conv_pre`、前两级上采样及 stage0/stage1 基本一致。
- 第一处大偏差是 `resblocks.6.activations.0.downsample.lowpass`，即 alias-free `DownSample1d` 的 depthwise/grouped `conv1d` 路径；stage2 之后误差被 AMP 残差块逐级放大，最终波形 max abs 约 1.9–2.0。
- CPU pad 后再执行 NPU grouped/depthwise `conv1d` 时误差只有约 `6.6e-4`，所以卷积不是触发点。`F.pad` 改为 `index_select` 手工复制后，364 帧完整 BigVGAN 的 CPU/NPU 误差降为 max `0.0255`、mean `0.00305`，363/365 帧分别为 max `0.0359/0.0291`。
- `mode="reflect"` 在该形状上没有误差，但会改变 BigVGAN 的模型定义，不能直接替代 replicate。

详细原始结果：

- `runs/bigvgan_codeswitch_compare_20261104/report.json`
- `runs/bigvgan_codeswitch_compare_20261104/report_non364.json`
- `runs/bigvgan_codeswitch_compare_20261104/layers_364.json`
- `runs/bigvgan_codeswitch_compare_20261104/stages_364.json`
- `runs/bigvgan_codeswitch_compare_20261104/lowpass_sweep.json`
- `runs/bigvgan_codeswitch_compare_20261104/pad_isolation.json`
- `runs/bigvgan_codeswitch_compare_20261104/pad_workaround.json`
- `runs/bigvgan_codeswitch_compare_20261104/verify_fix.json`

## 结论

已确认 NPU BigVGAN 存在与输入长度相关的数值错误。具体根因是 CANN/torch_npu 在真实 shape 下的 3D `F.pad(mode="replicate")` 实现错误覆盖内部数据；grouped `conv1d` 本身正常。短期可在 alias-free 路径使用等价的 `index_select` 手工 replicate 实现，避免 CPU 回退；修改后仍需重新跑音质和 ASR 评测。

## 364 帧时长与速度

- 当前 BigVGAN 配置为 24 kHz、hop=256，364 帧对应 `364×256/24000=3.8827 s`，输出长度为 93184 samples，约 3.883 秒。
- 实测触发的 `LowPassFilter1d`：CPU 约 25.4 ms，NPU 稳态约 0.35 ms；单个算子 CPU 慢约 70 倍。
- 完整 364 帧 BigVGAN：CPU 约 58.8 s/次，NPU 正常路径约 0.613 s/次。NPU 错误是数值正确性问题，不能用 CPU 全声码器回退作为性能方案。
