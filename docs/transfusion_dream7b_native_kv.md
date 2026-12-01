# Dream-7B native-KV Transfusion

> 2026-11-30归档说明：Dream Transfusion专属配置已按用户要求删除，本文保留历史实验参数和结果，旧启动命令不再作为当前入口。见[本次清理记录](../experiment_docs/inventory_20261130/CLEANUP.md)。

`configs/transfusion/dream7b_native_kv_stage1.yaml` adds the locally available
Dream-v0-Instruct-7B semantic branch while leaving the Qwen Transfusion configs
unchanged.  The same adapter also accepts Dream-v0-Base-7B by changing
`dream_path`.

The semantic branch loads Dream's native decoder (28 layers, hidden size 3584,
28 query heads and 4 KV heads). S3 embeddings and the 4097-way S3 prediction
head are Transfusion-owned, so Dream's text vocabulary head is not used. The
semantic objective is Dream-style masked DLM: a sampled random/span/mixed mask
replaces valid clean S3 embeddings with a learned S3 mask embedding, and
cross-entropy is computed only at those masked positions. The default mask-ratio
range is 0.15--0.95 with Dream's cosine schedule and span lengths 5--50.

The DLM pass and the acoustic conditioning pass are separate and explicit. The
former uses corrupted S3 tokens and Dream's native bidirectional decoder; its
logits use the same preceding-position alignment as the existing Dream DLM
trainer. The historical `gt_clean` conditioning choice re-encodes the complete
clean S3 sequence. Two train/inference-consistent choices are provided for the
new experiments:

| Config | FM semantic source during training | FM semantic source during inference |
| --- | --- | --- |
| `dream7b_dlm_latent_stage1/2.yaml` | K/V captured by the masked S3 forward used for the DLM loss | K/V captured by the final masked/denoising DLM forward before the last token commit |
| `dream7b_predicted_token_kv_stage1/2.yaml` | Predicted discrete S3 ids, re-encoded with the S3 embedding under autograd | Predicted discrete S3 ids, re-encoded with the S3 embedding |

The first variant intentionally keeps the final DLM mask embedding in the
semantic latent; it does not silently perform a second complete-token encode.
The second variant does perform a second encode, but it encodes the predicted
ids in both training and inference. In both variants semantic K/V remain in
the autograd graph, so FM gradients reach Dream. The DLM loss still ignores
padding and only scores masked positions.

The acoustic branch is an independent 28-layer Transformer with hidden size
1024, 16 query heads, 4 KV heads, head dimension 128 and FFN size 3072. For
each corresponding layer, Dream's native K/V and the acoustic K/V are joined
only along the sequence axis:

```text
K = cat([K_semantic, K_acoustic], sequence)
V = cat([V_semantic, V_acoustic], sequence)
```

The acoustic output concatenates its 16 query heads (2048 features) and then
uses the normal output projection back to 1024. No semantic K/V is detached;
the FM loss therefore backpropagates through the acoustic attention into Dream.

Position handling is inherited from the current Transfusion implementation:

* semantic RoPE uses `positions_from_mask` on Whisper + BOS + S3;
* acoustic RoPE starts at `context.mask.sum(1)`, the full semantic context
  length, and continues through the acoustic sequence;
* CFG only changes the key visibility of S3 positions; it never renumbers them;
* disabling the observed noisy-Mel prefix does not remove Whisper, BOS or S3.

The default stage config uses LoRA for Dream's linear layers to fit the 7B
backbone. `dream7b_native_kv_full_stage1.yaml` selects full semantic training;
the acoustic branch remains full in both cases. Stage 2 resumes at update 50k
and keeps the two learning-rate groups independent.

The TIMUSE-initialized variants are separate entries under
`configs/transfusion/dream7b_*_timuse_lora_stage{1,2}.yaml`; they retain the
LoRA architecture while using a 20k Stage 1 and 60k Stage 2 schedule with
10k checkpoint intervals.

At inference, Dream masked-DLM decoding runs first (`inference.semantic_steps`,
default 2). The selected `model.semantic_fm_conditioning` mode then builds the
acoustic K/V context as described above, after which FM Euler sampling runs for
`inference.steps` (default 8). FM CFG changes only S3 key visibility via
`drop=True`; Whisper, BOS, and the noisy-Mel acoustic input remain visible.

## Reusing the TIMUSE Dream LoRA

The TIMUSE-initialized ablations set
`model.timuse_lora_path` to the completed Dream Stage 2 checkpoint. After
Transfusion wraps Dream's decoder linears in its custom `LoRALinear` modules,
the loader imports only matching PEFT `lora_A/B` tensors from
`model_trainable`. It maps them to `semantic.decoder.layers.*.lora_a/lora_b`
and keeps the adapters trainable. The old Whisper condition encoder, audio
embedding/output head, optimizer, and RNG state are incompatible with the
Transfusion architecture and are skipped. The two-stage controller stages the
large source checkpoint on node-local storage before launching ranks.
