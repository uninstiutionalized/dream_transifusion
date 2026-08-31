# Online SenSE LLM training with Dream-GSR

This path trains SenSE's semantic LLM from random projector/LLaMA weights. It
keeps the pretrained Whisper large-v3 encoder and S3Tokenizer-v1 frozen.

The Stage 1 data settings intentionally match Dream-GSR's
`configs/train_varlen_s3_sense_16k_whisper_lw_lora64_stage1.yaml`:

- `configs/data/en_zh_mls_612_v2.yaml` weighted clean/noise/RIR inventory;
- 16 kHz waveform loading and V2 degradation;
- variable-length crops capped at 10 seconds;
- duration buckets at 3, 4.5, 6, 7.5, 9, and 10 seconds;
- `v2_stage1_balanced_16k.yaml` degradation policy;
- 50,000 optimizer updates at learning rate `5e-5`.

Dream-7B LoRA and its learned Whisper layer mixture are not copied: those are
Dream model components, not part of SenSE's published LLM architecture. SenSE
uses its frozen Whisper encoder, trainable projector, and randomly initialized
causal LLaMA.

The repositories must be siblings by default:

```text
parent/
  SenSE/
  dream-gsr/
```

All Dream-GSR paths can be overridden through Hydra. Start Stage 1 with:

```bash
accelerate launch -m sense.train.train_llm_online \
  --config-name SenSE_LLM_Online_16k_Stage1
```

For a smoke test, use a separate checkpoint directory and a small epoch:

```bash
accelerate launch -m sense.train.train_llm_online \
  data.samples_per_epoch=32 \
  data.num_workers=0 \
  optim.max_updates=2 \
  ckpts.save_dir=ckpts/SenSE_LLM_online_smoke
```

The Dream-GSR manifests and duration indices must resolve on the training host.
The referenced `en_zh_mls_612_v2.yaml` inventory is versioned in Dream-GSR, but
its generated JSON manifests are machine-local and are not present in a fresh
checkout. Copy/generate them on the training host, or point `data.data_config`
at your own Dream-GSR-schema inventory.
Online degradation stays in DataLoader workers. Clean S3 targets are extracted
on each training rank after the batch reaches the GPU, and EOS token 4098 is
appended before causal-language-model loss computation.
