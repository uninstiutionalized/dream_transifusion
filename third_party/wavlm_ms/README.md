# Microsoft WavLM (unilm) for `.pt` checkpoints

Vendored from [microsoft/unilm wavlm](https://github.com/microsoft/unilm/tree/master/wavlm)
(via local `AudioFeatExtraction/wavlm`).

Used when `wavlm_path` points to a Microsoft-style checkpoint such as `WavLM-Large.pt`
(`torch.load` dict with `cfg` + `model`). HuggingFace `WavLMModel.from_pretrained` paths
are still supported when `wavlm_path` is a hub id or transformers directory.
