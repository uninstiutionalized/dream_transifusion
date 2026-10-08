# No-reference CFM enhancement fine-tuning

This training path specializes the pretrained SenSE CFM as an acoustic speech-enhancement backend.
It never exposes clean/reference mel as a condition. The model receives full degraded audio plus clean
S3Tokenizer-v1 targets during training; inference supplies full noisy audio plus upstream-predicted S3 codes.

## Data contract

- Clean source files must have an original sample rate of at least 24 kHz. Filtering happens before resampling.
- Accepted clean files are converted to exactly 24 kHz before cropping and degradation.
- Degraded audio remains a 24 kHz tensor, but may contain low-bandwidth/codec/packet-loss effects.
- S3 codes are extracted online from clean audio by a frozen `speech_tokenizer_v1` model.
- Clean CFM condition mask is fixed at 100%; noisy condition mask is fixed at 0%.

Dataset, source weight, noise and RIR declarations use the Dream-GSR YAML schema. The default eligible
source mix is `src/sense/configs/data/cfm_clean24k.yaml`. MLS, ESD and other sources below 24 kHz are
intentionally absent.

The default `src/sense/configs/degradation/v2_unified.yaml` is a single-stage policy. It combines the
ordinary and recoverable coverage of Dream-GSR V2 Stage 1 with Stage 2 hard/compound cases; training does
not switch degradation policies or require a stage-continuation checkpoint.

## Start a new fine-tune run

```bash
accelerate launch -m sense.train.train_cfm_enhancement \
  --config-name SenSE_CFM_Enhancement_FT \
  ckpts.init_checkpoint=/path/to/SenSE_CFM.safetensors \
  model.s3.download_root=/path/to/s3tokenizer/ckpts
```

Override dataset or degradation policy without changing code:

```bash
accelerate launch -m sense.train.train_cfm_enhancement \
  data.data_config=/path/to/clean24k.yaml \
  data.degradation_config=/path/to/degradation.yaml
```

`ckpts.resume=false` initializes only from `init_checkpoint`, with fresh optimizer and scheduler state.
Set `ckpts.resume=true` only when `ckpts.save_dir` contains a Trainer checkpoint from the same run.

## Inference contract

Use `no_ref_audio=True`, `no_noisy_audio=False`, and `cfg_strength=0.0`. Strict training never creates an
unconditional noisy/text branch, so classifier-free guidance should remain disabled for this checkpoint.
The general inference defaults are now CFG 0.5 and 8 steps for the paper Base model. Pass
`--cfg_strength 0.0` explicitly for this strict fine-tune recipe, including when calling
`enhance_waveform_chunked` or `CFM.sample` directly; do not rely on their defaults to disable CFG.
See the [inference guide](../src/sense/infer/REAMD.md) for parameter overrides.
