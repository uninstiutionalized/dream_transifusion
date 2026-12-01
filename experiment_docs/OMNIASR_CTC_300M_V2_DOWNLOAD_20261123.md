# OmniASR-CTC-300M-v2 checkpoint probe

The checkpoint was located on the ModelScope domestic mirror:

- Model page: `https://www.modelscope.cn/models/eclipse005/omniASR-CTC-300M-v2`
- Local directory: `/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/omniASR-CTC-300M-v2`
- Weight: `/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/omniASR-CTC-300M-v2/model.safetensors`
- Weight size: 1,303,988,352 bytes
- SHA-256: `606d849a55b746e698976b8a979b597f4902be7a799ecf723dd283d6210e5871`

The model loads with `transformers.Wav2Vec2ForCTC` and has 325,983,920
parameters. Its configuration is 24 transformer layers, hidden size 1024, and
seven convolutional feature-extractor layers with strides
`[5, 2, 2, 2, 2, 2, 2]`. The total stride is 320 samples at 16 kHz, so the
last hidden state is approximately 50 frames/second. It is therefore
time-rate compatible with the project's S3 50 Hz semantic stream. The CFM
Mel stream remains at 24 kHz with hop 256 (93.75 frames/second), so the CTC
stream must enter through the existing text/condition alignment path rather
than being concatenated directly to Mel frames.

The convolutional output uses the exact Wav2Vec2 floor-convolution length, so
it can be one frame shorter than a simple `ceil(samples / 320)` S3 length at
segment boundaries (for example, 160,000 samples produces 499 frames). The
adapter must carry the valid lengths and explicitly trim or pad the hidden
state when forming a CFM batch.

On URGENT clean `fileid_1`, the CPU forward succeeded and produced:

```text
input: 16 kHz, 6.8926 s
last_hidden_state: (1, 344, 1024), float32, finite
CTC logits: (1, 344, 10288)
```

The CTC argmax tokenizer also decoded successfully (`"i'm sorry i did that to
you"` on the 2-second probe crop).

The same model ran on local Ascend 910B4 `npu:0` in the existing
`ascend-cfm-cann8.2-torch2.6` container. For a 2-second input, the first NPU
forward took 11.56 s including shape compilation; subsequent identical forwards
took 0.0265–0.0279 s. The NPU output shape was `(1, 99, 1024)` and all values
were finite. Against the CPU float32 forward on the same input, the hidden-state
absolute difference was mean 0.01137 and max 0.81374 (about 1.32% of the mean
absolute activation), so a CPU/NPU numerical parity check is still needed
before using it as a deterministic target.

This confirms that the model can serve as a frozen continuous semantic encoder.
It is not a discrete 10,288-way semantic tokenizer for CFM input: the proposed
condition is the final `(B, T≈50 Hz, 1024)` hidden state, followed by a learned
projection to the CFM text-condition width (currently 512 in the 22-layer
configs). No training configuration was changed in this probe.
