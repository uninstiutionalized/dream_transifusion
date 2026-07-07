# Known Bugs

This file tracks concrete bugs found during the current repository review.
It intentionally excludes configuration differences between smoke-test and
full-training YAML files unless they are proven to fail at runtime.

## Confirmed

### `infer_demo.py` fills too few tokens per denoising step

- File: `enhance_dream/infer_demo.py`
- Area: iterative inference / remasking schedule
- Current behavior: `num_to_fill` is computed as `L * fill_ratio / steps`, while `fill_ratio` is already `(s + 1) / steps`.
- Impact: the loop fills roughly `L * (s + 1) / steps^2` positions per step, so most tokens remain masked until the final one-shot argmax pass. This weakens the intended iterative denoising behavior.
- Suggested fix: compute per-step newly filled tokens, for example `int(L * (s + 1) / steps) - int(L * s / steps)`, clamped to at least 1 while masks remain.

### `--resume latest.pt` raises `KeyError`

- File: `train.py`
- Area: checkpoint resume
- Current behavior: `save_checkpoint()` writes full checkpoints as `checkpoint_step_*.pt`, but writes `latest.pt` as a pointer containing only `{"path": ..., "step": ...}`.
- Impact: passing `--resume path/to/latest.pt` makes the resume code access `checkpoint["model_trainable"]`, which does not exist in `latest.pt`.
- Suggested fix: detect pointer checkpoints and load their `path`, or make `latest.pt` a full checkpoint/symlink equivalent.

### `train_step_demo.py` expects stale batch keys

- File: `enhance_dream/train_step_demo.py`
- Area: demo training step
- Current behavior: the demo reads `batch["audio"]` and `batch["source"]`.
- Impact: the repository dataloader emits `batch["clean"]` and `batch["degraded"]`, so using this demo with the current data pipeline raises `KeyError`.
- Suggested fix: update the demo to use `clean` / `degraded`, or add a small compatibility helper that accepts both field names.

### `WavTokenizerCodec.encode_wav()` assumes caller-normalized input

- File: `enhance_dream/wavtokenizer_codec.py`
- Area: codec wrapper
- Current behavior: `encode_wav()` only normalizes 1D input to 2D. It does not move tensors to `self.device` and does not handle `[B, C, T]` inputs.
- Impact: direct calls from demos or new code can fail with device mismatch or unexpected shape errors. The main training path currently prepares inputs more carefully, so this is mostly a wrapper robustness bug.
- Suggested fix: move `wav` to `self.device`, convert `[B, C, T]` to mono `[B, T]`, and assert the final input rank before calling WavTokenizer.

## Not Counted As Bugs

### Smoke-test and full-training WavTokenizer configs differ

- Files: `configs/train_smoke.yaml`, `configs/train_local.yaml`
- Reason: the smoke config is allowed to use a different lightweight or test-oriented setup from full training. This should only be treated as a bug if the actual full-training config fails to load at runtime.
