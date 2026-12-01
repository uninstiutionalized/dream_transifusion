# SMDM-170M 昇腾适配记录

## 来源与本地代码

- 官方实现：`https://github.com/ML-GSAI/SMDM`（ICLR 2025，Scaling up Masked Diffusion Models on Text）。
- 官方模型仓库：`https://huggingface.co/nieshen/SMDM`；本次目标权重为 `mdm_safetensors/mdm-170M-10e18.safetensors`。
- 本地实现：`third_party/SMDM/`。
- 独立环境：`smdm_ascend`，路径为 `/aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/envs/smdm_ascend`。

## 昇腾改动

上游代码硬依赖 CUDA `flash-attn`、`rotary_emb`、`xformers`、`dropout_layer_norm` 和 `xentropy_cuda_lib`。本地保留这些 CUDA 路径，并增加 CPU/NPU 数学等价回退：

- NPU/CPU 使用实数 RoPE；
- NPU/CPU 使用普通 SwiGLU 和 RMSNorm；
- NPU/CPU 使用 PyTorch scaled dot product attention；
- NPU/CPU 使用 PyTorch cross entropy；
- RoPE cache 在设备变化时自动重建，避免 CPU→NPU 后误用 CPU buffer。

## 已完成验证

在 CANN 8.2、PyTorch 2.6、torch_npu 环境中，用 `Diff_LLaMA_170M` 随机初始化模型做 CPU/NPU forward smoke：输出形状均为 `(1, 8, 32000)`，最大绝对差 `3.814697265625e-06`，argmax 完全一致。

## 官方权重与正式 smoke 结果

官方权重已上传并移动到：

`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/smdm/mdm-170M-10e18.safetensors`

文件大小为 `876215712` bytes，safetensors 可正常读取，共 129 个 tensor。CPU/NPU 正式权重 smoke（序列长度 16、预热 1 次、计时 2 次）结果：CPU 平均 forward `1.24685 s`，NPU 平均 forward `0.02739 s`；最大绝对差 `2.4840e-05`，平均绝对差 `3.5469e-06`，argmax 完全一致。

结果文件：`experiment_docs/smdm_170m_parity.json`。

复现实验：

```bash
source /aistor/sjtu/hpc_stor01/home/chenguanyu/anaconda3/etc/profile.d/conda.sh
conda activate smdm_ascend
python scripts/smdm_ascend_parity.py \
  /aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/smdm/mdm-170M-10e18.safetensors --npu \
  --output experiment_docs/smdm_170m_parity.json
```
