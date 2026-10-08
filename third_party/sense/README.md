# Vendored SenSE inference sources

Subset of [ASLP-lab/SenSE](https://github.com/ASLP-lab/SenSE) used by Dream-GSR
`s3_sense` decode (`CFM.sample` + DiT + MelSpec + BigVGAN).

Weights are **not** included. Point configs at a local SenSE checkpoint tree:

- `SenSE_CFM.safetensors`
- `bigvgan_v2_24khz_100band_256x/bigvgan_generator.pt`
- `speech_tokenizer_v1.onnx` (S3Tokenizer, via pip `s3tokenizer`)

Trainer / LLM / extra backbones are omitted. Package imports are stubbed in
`enhance_dream/sense_flow_decoder.py` so SenSE's original `__init__.py`
(trainers) is never executed.

`model/cfm.py` includes the duration-vector fix for variable-length batched
sampling (the upstream `sample()` used to overwrite `duration` with the
padded batch width).
