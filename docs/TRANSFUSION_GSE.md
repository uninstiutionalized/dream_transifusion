# Qwen3 Transfusion GSE

This independent pipeline combines a Qwen3 autoregressive S3 predictor and a
Qwen3 non-autoregressive Mel flow model. Both transformer branches initialize
from the local `Qwen3-0.6B-Base`; their parameters are not shared. It follows
YuE2's per-layer AR/NAR Mixture-of-Transformers attention structure, adapted to
speech enhancement, and does not require YuE2 weights or its music VAE.

## Inputs and objectives

The semantic sequence is frozen Whisper large-v3 features (learned layer mix
and projection), S3 BOS, and clean S3 history. Only S3 successors and EOS receive
next-token cross entropy. S3 code 0 is a valid code; explicit lengths, never the
value of padding tokens, define valid positions.

At each acoustic layer, queries attend to that layer's semantic K/V and all
valid acoustic frames. Semantic attention is causal and cannot see acoustic
states. In the new `noisy_mel_layout: prefix` configuration, the acoustic
sequence is `[noisy Mel frames; x_t frames]`, concatenated in **time**, with a
shared 100-to-1024 projection. The timestep embedding is added only to `x_t`.
Both acoustic segments use bidirectional attention; prefix hidden states can
attend to flow states, while the observed input Mel remains fixed. Padding is
masked in both segments and does not advance their valid RoPE positions.

`use_noisy_mel: false` removes **only the noisy Mel frames**. It never removes
Whisper/BOS, S3 tokens, semantic K/V, or the flow segment, and NTP training is
unchanged. The condition switch and semantic CFG dropout are independent:

| Setting | Semantic K/V visible to flow | Acoustic sequence |
| --- | --- | --- |
| noisy Mel on, GT/predicted | Whisper/BOS + GT/predicted S3 | noisy Mel, then `x_t` |
| noisy Mel off, GT/predicted | Whisper/BOS + GT/predicted S3 | `x_t` |
| noisy Mel on, CFG drop | Whisper/BOS | noisy Mel, then `x_t` |
| noisy Mel off, CFG drop | Whisper/BOS | `x_t` |

Flow interpolation is `x_t=(1-t)*epsilon+t*clean_Mel`, with uniform `t` and
standard Gaussian epsilon; the target velocity is `clean_Mel-epsilon`.
The regression head, FM loss and ODE update use **only the flow segment**.
There is no target or direct regression loss for noisy Mel prefix frames;
their conditioning path still receives gradients through attention. Noisy Mel
is neither added to `x_t` nor used as its initial state. Each loss averages
valid target positions per utterance, then averages the batch.
The default loss is NTP + FM, with configurable weights. Mel is the existing
24 kHz/100-band BigVGAN log-magnitude representation (FFT/window 1024, hop 256).

With `semantic_fm_grad: true` (the current prefix configs), FM consumes
**differentiable semantic K/V**, matching YuE2's per-layer MoT attention:
`FM -> acoustic attention -> semantic K/V -> semantic transformer / input
embedding / Whisper layer mix and projector`. Semantic representation
parameters receive both NTP and FM gradients; acoustic parameters receive FM
gradients. Each optimizer group retains its own learning rate regardless of
the source of its gradient. The untied S3 output classifier is trained by NTP;
FM does not differentiate through discrete argmax/sampling. The final semantic
normalization/last-layer paths used only by the classifier likewise have no
direct FM route. Whisper/S3 pretrained encoders and the vocoder remain frozen.

Reference: YuE2 commit `1647252d68b70cbead046ffd3f7caf036dde47ee`,
[`DecoderLayer.forward`](https://github.com/multimodal-art-projection/YuE/blob/1647252d68b70cbead046ffd3f7caf036dde47ee/src/yue2/modeling_yue2.py#L245)
merges per-type Q/K/V and applies hybrid attention without detach. Its public
`nar_velocity` helper has `no_grad` because it is an **inference** wrapper;
that decorator is not the training gradient policy. Our separated execution
is tested against the equivalent joint block-attention forward and gradients.

## Three condition modes

`pred_condition_prob` and `cond_drop_prob` are final, mutually exclusive
per-sample proportions; their sum must not exceed 1. Current training uses 0 and .2,
leaving .8 for GT. Predicted-token training and predicted-mode validation are disabled.
Historical experiments used .2 and .2. These are mutually exclusive outcomes.

1. GT: clean S3 semantic K/V from the teacher-forced NTP forward.
2. Prediction: free-running AR conditioned only on the noisy Whisper prefix.
   Generation is no-grad, greedy by default, with LoRA dropout disabled. It
   uses a bounded incremental KV cache, EOS and a duration-derived length cap.
   During training, the generated tokens are then re-encoded in one causal
   semantic pass **with autograd**, using normal training dropout. FM uses
   this differentiable context, not the no-grad generation cache. Validation
   and inference can reuse the cached K/V because no backward is required.
   No GT prefix or teacher-forced argmax is substituted. Generated lengths and
   cap events are logged. Empty generated sequences retain the Whisper prefix.
3. Drop: acoustic queries see the Whisper/BOS prefix and optional noisy Mel, but cannot
   attend to S3 positions. The causal prefix cannot contain clean S3 information.
   Dropout changes visibility without changing RoPE positions.

Every mode still trains NTP against the full clean target. Inference CFG uses
the same dropped context and `v_cond + strength*(v_cond-v_null)`, with default
strength .5 and 8 Euler steps. Semantic K/V is reused throughout ODE sampling.

## Configuration and commands

Use [the prefix config](../configs/transfusion/qwen3_06b_prefix.yaml), or
[the no-noisy-Mel ablation](../configs/transfusion/qwen3_06b_prefix_no_noisy.yaml).
The latter changes only `use_noisy_mel` and the output directory. Resolved
defaults are validated in `enhance_transfusion/config.py` and saved with each
checkpoint. Both branches support `lora` or `full`; current stage configs select
full fine-tuning of both branches. Historical LoRA configs remain readable for inference.
Stage 1 peak learning rates are `5e-5` and `1e-4`, each with 2000 warmup
updates and cosine decay over 100k updates. Stage 2 continues to absolute update
300k with rates `1e-5` and `2e-5`, zero warmup, and a fresh cosine schedule
starting at update 100k. It retains the model and Adam state. New input/output modules belong to their respective
branch's parameter group. The schedules preserve separate learning rates.
Offline W&B and TensorBoard contain global sample-weighted losses and both learning rates;
JSONL training metrics are retained separately for every rank. Validation
metrics are reduced across all ranks.

As of 2026-10-18, new prefix configs use
[`emilia_ovrl340_noise_full.yaml`](../configs/data/emilia_ovrl340_noise_full.yaml):
only the six-language Emilia package is used for clean speech, with calibrated DNSMOS
**OVRL > 3.40** and indexed original durations in **[0.5, 30] seconds**. The active recipe
has 8,553,229 clean files / 23,674.391855 hours. MLS and other clean sources are historical
alternatives under `configs/data/archive/`.
The repository's active sampler resamples decoded audio to 24 kHz and reuses CFM's
`dynamic_frames` path. Source weights are retained hours from the canonical duration
index; files are drawn with replacement, sorted by `min(duration, 10 s)`, and then
shuffled into batches. The language mix therefore follows retained audio duration
rather than the historical English:Chinese:all-other `7:2:1` file-count rule.
Noise and RIR retain the same inventories as the preceding recipe.
See [the current inventory and sampling record](../experiment_docs/TRANSFUSION_LANGUAGE_SAMPLING_20261008.md).
Training now reuses CFM's dynamic `FrameSampler` and online `Pairs` pipeline:
draw 65,536 files per window, group by duration capped at 10 seconds, bound each
reference-rank batch at 38,400 padded Mel frames / 128 utterances, then shuffle.
Recordings longer than 10 seconds are randomly cropped by the same CFM Pairs
pipeline; shorter recordings keep their valid lengths. The clean inventory's
original-duration filter remains 0.5–30 seconds.
Four physical ranks each accumulate two of eight reference-rank batches, retaining
the same global samples, seeds and 307,200-frame effective cap as eight ranks.
Each original batch executes one forward/backward; there is no extra subdivision.
Stage counts are 100k + 200k updates, approximately preserving total valid frames
of the preceding larger-batch recipe. Warmup doubles to preserve its audio exposure.
The consumed data cursor, real frames and audio hours are saved in checkpoints;
prefetched tickets are not counted as consumed. Fixed-item and old sorted batching
implementations were removed; historical configs can still be loaded for inference.
See [batching, training and validation](../experiment_docs/TRANSFUSION_10S_DIRECT_BATCH_20261008.md).
The old 30-second/microbatch recipe remains readable; reproduce its training
with the frozen source under its historical run, not the current training entry.
Current entries select Stage 1; the two-stage controller switches from the
historical 24 kHz balanced policy to the hard policy at the saved boundary.
New runs use separate `stage1` and `stage2` output directories under a frozen run root.
The `*_stage{1,2}_random_batch.yaml` configs preserve the preceding random batches.
The `*_stage{1,2}_all_clean.yaml` configs preserve the previous full-clean curriculum.
The `*_unified_data.yaml` configs preserve the previous 20k unified-policy recipe.
The two
`qwen3_06b_prefix*_clean24k_data.yaml` configs preserve the previous 24 kHz recipe;
the `qwen3_06b_prefix*_legacy_data.yaml` files reproduce the previous joint recipe;
historical CFM/Bridge configs and the default legacy data index are unchanged.

From the repository root inside the validated Ascend image:

```bash
python -m pip install tensorboard wandb
python scripts/train_transfusion_two_stage.py --num-processes 4 --dry-run
python scripts/train_transfusion_two_stage.py --num-processes 4
# Continue whichever stage was interrupted, preserving the same world size:
python scripts/train_transfusion_two_stage.py --num-processes 4 --resume
# For the no-noisy-Mel ablation, add --no-noisy-mel to the controller.
python -m enhance_transfusion.inference \
  --checkpoint runs/transfusion_10s_frames_20261008/stage2/latest.json \
  --input /absolute/path/to/noisy_audio --output-dir runs/transfusion_inference \
  --device npu --steps 8 --cfg-strength 0.5
python -m enhance_transfusion.inference \
  --checkpoint runs/transfusion_10s_frames_20261008/stage2/latest.json \
  --export runs/transfusion_10s_frames_20261008/stage2/model_inference.pt
```

Run the controller once inside a single VC task with four allocated NPUs;
it invokes `accelerate launch` for each stage. Do not wrap the controller itself
in another distributed launcher. Before resume, it copies the checkpoint once
to the node's local disk for all ranks to read. `--output-root PATH` places the
two outputs in `PATH/stage1` and `PATH/stage2`.
The reference batch is 38,400 frames per NPU, with two reference batches accumulated
per physical rank on four NPUs and one on eight NPUs. Scheduler
allocation, node pinning and same-path mounts still follow `AGENTS.md`.
Stage policies, manual commands, and smoke results are recorded in
[the two-stage integration record](../experiment_docs/TRANSFUSION_TWO_STAGE_20261008.md).

The previous [feature-concat config](../configs/transfusion/qwen3_06b.yaml) and
its smoke configurations are retained for reproducibility. Its
`noisy_mel_layout: concat` projects per-frame `[x_t, noisy Mel]` from 200 to
1024 (100 when disabled). Historical configs/checkpoints without the layout
field still resolve to `concat`. Prefix experiments must select `prefix`
explicitly and start from Qwen weights; there is no automatic conversion of
the old trained input projection. Inference reconstructs the checkpoint's
saved layout and switch. Strict loading rejects a layout or switch mismatch,
even when projection shapes happen to match. Select the noisy Mel ablation
in a separate training config/output directory rather than silently changing
the conditioning of a checkpoint during resume.

The original smoke/concat configs and saved configs without `semantic_fm_grad`
retain the old `false` behavior **only for historical reproduction**. Current
prefix configs explicitly set it to `true` and use separate joint output paths.
Checkpoints save this training policy, and strict loading rejects an implicit
change on resume. The previous detached prefix experiments can be reproduced
using their saved `config.json`; their speed measurements do not validate the
new backward path. Old checkpoints remain usable for inference with their
saved configuration. Start new joint runs from Qwen for a clean comparison.

Inference exports contain trained parameters and the resolved configuration;
they require the referenced local Qwen and frozen Whisper/BigVGAN weights, but
not the optimizer checkpoint. Training checkpoints also retain optimizer,
schedule position and per-rank RNG. `latest.json` is an atomically replaced
pointer to a completed checkpoint. An inference export cannot resume training.
Online worker queues restart on resume, but consumed frame-sampler cursors and
ticket-specific crop/degradation seeds replay the next unconsumed audio batch.
Resume requires the original physical world size for per-rank model RNG state.
For multi-rank loading, stage the Qwen safetensors on node-local storage and set
`TRANSFUSION_QWEN_PATH`; stage resume checkpoints and set
`TRANSFUSION_RESUME_CHECKPOINT`. Saved config keeps the original portable path.

Input directories are traversed recursively. Outputs preserve relative paths,
are 24 kHz PCM24 WAV, and cannot overwrite existing audio. Long recordings use
10-second chunks with 1-second overlap in the current prefix configurations;
tails retain their real length. Current training randomly crops audio to at most 10 seconds.
Historical checkpoints retain their saved inference settings; use
`--chunk-seconds 10 --overlap-seconds 1` to override them explicitly. Each run
writes a manifest and summary with actual inference settings.

## Ascend validation

Follow [AGENTS.md](../AGENTS.md) and [Ascend setup](../docker/README.ascend.md).
Use one VC task with N locally launched processes; never distribute ranks
across machines. Source CANN and mount the home directory at the same path.
The recommended CPU budget is 4 threads per rank.

```bash
python -m pytest -q tests/test_transfusion.py tests/test_transfusion_batching.py tests/test_transfusion_accumulation.py tests/test_transfusion_stages.py tests/test_transfusion_ascend.py
python scripts/prepare_transfusion_run.py --output runs/transfusion_frame_smoke --reference-world-size 1 --smoke-updates 2
python scripts/train_transfusion_two_stage.py --num-processes 1 \
  --stage1-config runs/transfusion_frame_smoke/stage1.yaml \
  --stage2-config runs/transfusion_frame_smoke/stage2.yaml --smoke
python -m enhance_transfusion.profile --config configs/transfusion/qwen3_06b_prefix.yaml \
  --output-dir runs/transfusion_profile --durations 2 5 10 --batch-sizes 1 2 \
  --modes gt drop --warmup 3 --iterations 10
```

Legacy configs compute spectral DSP on CPU. The A800-aligned Ascend configs
`qwen3_06b_prefix_10s_fast_stage{1,2}.yaml` select `data.spectral_device: npu`
for numerically checked FP32 resampling, STFT and Mel extraction. Whisper/S3 transformer computation, both Qwen
branches, trainable projections, and BigVGAN must execute on allocated NPUs.
The profiler audits module and actual input devices, reports stage timings,
generated tokens and memory, and optionally exports an operator trace. Its
synchronization measures individual phases; normal training records whole-update
wall time and memory without adding per-layer timing barriers.
AR generation is inherently more expensive than GT conditioning; report the
three modes separately rather than comparing their aggregate time to old CFM.
Mode selection is per utterance on each rank. A distributed update waits for
the slowest rank, so one rank's AR generation can delay GT/drop ranks; a 20%
prediction proportion does not imply only 20% of multi-rank updates perform AR.
The NPU path shares RoPE factors between layers and uses fused RMSNorm. During
no-grad AR generation, LoRA weights are temporarily merged on the NPU and freed
afterward; training parameters and their gradients remain separate. The merged
weights are refreshed for every generation, including after optimizer updates.
Single-token, no-grad BF16 AR attention uses CANN's incremental inference
kernel with native GQA; trainable attention uses backward-capable CANN fusion
attention, with TND packing for padding and CFG holes. The A800-aligned fast
path also uses causal TND for fully valid semantic sequences, custom packing
gradients and a RoPE backward that only computes input gradients.
Cached token embeddings use the same dtype as the Whisper/BOS prefix and the
teacher-forced sequence, keeping BF16 residual computation consistent while
the trainable embedding parameters remain FP32.
`TRANSFUSION_NPU_FUSED=0` disables fused RMSNorm, temporary LoRA merging and
incremental attention for diagnosis. BF16 merging may introduce normal rounding differences in generated
token choices; it does not change the conditioning objective or decoding cap.

The CANN FlashAttention mask explicitly includes the query dimension. The online
loader uses CFM's spawn-safe Pairs and explicitly sharded frame tickets without
another Accelerate loader shard. `scripts/verify_transfusion_acceptance.py` verifies saved
training/inference outputs; `scripts/summarize_transfusion_profile.py` reports
warmup-excluded timing statistics and NPU kernel traces.
`scripts/verify_transfusion_frame_run.py` checks real ticket paths/seeds, effective
batch size, rank agreement, runtime devices and measured memory/timing from logs.

Implementation validation and measured performance are tracked in
[the acceptance record](../experiment_docs/TRANSFUSION_ASCEND_20261007.md).
The new prefix layout has its own
[acceptance record](../experiment_docs/TRANSFUSION_PREFIX_ASCEND_20261007.md).
The corrected joint-gradient path is validated separately in
[the joint-training record](../experiment_docs/TRANSFUSION_JOINT_ASCEND_20261007.md).
Short smoke checkpoints establish execution correctness, not enhancement quality.

The A800-aligned implementation and measured speed are recorded in
[the Ascend alignment benchmark](../experiment_docs/TRANSFUSION_A800_ALIGNMENT_20261008.md).
Select its two configs explicitly through the existing controller's
`--stage1-config` and `--stage2-config` arguments. Original configs and outputs
remain available for reproduction. A bounded fresh diagnostic can use
`python -m enhance_transfusion.train --config CONFIG --benchmark --stop-after-updates 6`
under the distributed launcher; it runs the real data/training path without saving short-run weights.
