# Known Bugs

This file tracks concrete bugs found during the current repository review.
It intentionally excludes configuration differences between smoke-test and
full-training YAML files unless they are proven to fail at runtime.

## Confirmed

### Variable-length inference can create an almost full-window crossfade near the training-length cap

- Files: `enhance_dream/inference.py`, `scripts/infer_batch.py`
- Area: long-form variable-length inference / chunk placement and stitching
- Status: fixed. Variable-length chunked restore uses `_varlen_chunk_starts()` (fixed hop, last window may be short) and passes `valid_lengths` into Dream/CFM. Fixed-length restore still end-aligns via `_chunk_starts()`.
- Training/inference setting: a variable-length model whose maximum training
  duration is `seconds` (for example, 10 seconds), with a configured overlap
  shorter than the window (for example, 1 second).

The new capped inference path correctly prevents any individual Dream restore
window from exceeding the training maximum. However, long variable-length
inputs currently reuse `_chunk_starts()`, whose final window is forcibly
end-aligned:

```python
starts = list(range(0, num_samples - chunk_samples + 1, hop_samples))
last = num_samples - chunk_samples
if not starts or starts[-1] != last:
    starts.append(last)
```

This is reasonable for a fixed-length model that requires every restore window
to have exactly the training length, but it is wrong for the variable-length
path because that model can restore a shorter final window natively.

For example, with:

```text
maximum/window = 10.0 seconds
configured overlap = 1.0 second
hop = 9.0 seconds
input duration = 10.1 seconds
```

the current code produces:

```text
starts = [0.0, 0.1]
window 1 = [0.0, 10.0]
window 2 = [0.1, 10.1]
actual overlap = 9.9 seconds
```

`_stitch_chunks_with_crossfade()` infers the overlap from the start positions,
so it really crossfades the two independently restored outputs over 9.9
seconds, even though the manifest still reports `overlap_seconds=1.0`.

#### Impact

- A 10.1-second file performs two 10-second Dream restores instead of a
  10-second restore followed by a 1.1-second restore.
- The reported overlap does not describe the overlap actually used.
- Almost the whole utterance may be a linear mixture of two Dream outputs that
  saw different window contexts. Because Dream restoration is context-sensitive,
  this can blur transients/phonemes, change timbre or loudness, and introduce
  inconsistent details.
- The behavior is worst for inputs only slightly longer than the training cap,
  so ordinary exact-multiple tests do not expose it.

#### Expected variable-length behavior

Variable-length long-form inference should keep the hop fixed and allow the
last window to be shorter than the maximum:

```text
starts = [0.0, 9.0]
window 1 = [0.0, 10.0]  (10.0 seconds valid)
window 2 = [9.0, 10.1]  (1.1 seconds valid)
actual overlap = 1.0 second
```

A suitable start-generation rule is:

```python
starts = [0]
while starts[-1] + chunk_samples < num_samples:
    starts.append(starts[-1] + hop_samples)
```

For `chunk=100` and `overlap=10` (`hop=90`), this should give:

```text
total=101 -> starts=[0, 90],      valid_lengths=[100, 11]
total=190 -> starts=[0, 90],      valid_lengths=[100, 100]
total=191 -> starts=[0, 90, 180], valid_lengths=[100, 100, 11]
```

The fixed-length training path may retain the existing end-aligned behavior.
Use a separate helper such as `_varlen_chunk_starts()`, or add an explicit
variable-length chunk mode rather than silently changing fixed-length restore.

#### Required implementation detail

If the final short chunk is zero-padded to `chunk_samples` so chunks can be
stacked, its real sample count must be passed through `valid_lengths`:

```python
batch_valid_lengths = torch.tensor(
    valid_lengths[batch_start:batch_end],
    dtype=torch.long,
)

restored_batch, num_tokens = _restore_chunk_batch_with_oom_fallback(
    batch,
    ...,
    valid_lengths=batch_valid_lengths,
)
```

This is necessary so that tokenizer/code lengths, condition masks, Dream target
lengths, SenSE CFM durations, and decoder durations all describe the real short
window. Padding the final chunk to 10 seconds without `valid_lengths` would
incorrectly turn it back into fixed-length inference.

#### Regression tests

Add tests covering at least:

- `total=101, chunk=100, overlap=10`: starts `[0, 90]`, valid lengths
  `[100, 11]`, and actual overlap `10`.
- `total=190, chunk=100, overlap=10`: starts `[0, 90]` and two full windows.
- `total=191, chunk=100, overlap=10`: starts `[0, 90, 180]` and final valid
  length `11`.
- Every valid window length is at most the training maximum, the windows cover
  the complete source without gaps, and adjacent windows use the configured
  overlap.
- The final short window's code length and CFM/decoder duration come from its
  valid length, not its padded tensor width.

The existing `2.0 s input / 1.0 s cap / 0 overlap` test is an exact multiple
and therefore cannot detect this boundary case. Include an integration case
equivalent to `10.1 s input / 10.0 s cap / 1.0 s overlap`.

### `infer_demo.py` fills too few tokens per denoising step

- File: `enhance_dream/infer_demo.py`
- Area: iterative inference / remasking schedule
- Current behavior: `num_to_fill` is computed as `L * fill_ratio / steps`, while `fill_ratio` is already `(s + 1) / steps`.
- Impact: the loop fills roughly `L * (s + 1) / steps^2` positions per step, so most tokens remain masked until the final one-shot argmax pass. This weakens the intended iterative denoising behavior.
- Suggested fix: compute per-step newly filled tokens, for example `int(L * (s + 1) / steps) - int(L * s / steps)`, clamped to at least 1 while masks remain.

### `--resume latest.pt` raises `KeyError`

- File: `train.py`
- Area: checkpoint resume
- Status: fixed. `load_resume_checkpoint()` now detects pointer checkpoints and loads the referenced full `checkpoint_step_*.pt`.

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

### AppleDouble sidecar files can be scanned as audio

- File: `online_degrade_pairs/audio_file_dataset.py`
- Area: dataset scanning / noise and RIR lists
- Status: fixed. `scan_audio_files()` now skips macOS `._*` sidecar files and `__MACOSX` archive metadata directories.

## Not Counted As Bugs

### Smoke-test and full-training WavTokenizer configs differ

- Files: `configs/train_smoke.yaml`, `configs/train_local.yaml`
- Reason: the smoke config is allowed to use a different lightweight or test-oriented setup from full training. This should only be treated as a bug if the actual full-training config fails to load at runtime.
