# Native latent CFM reimplementation

The former Native Audio DLM-CFM experiments and their outputs were retired on
2026-11-23. The replacement keeps the original SenSE CFM/DiT path and changes
only the semantic condition at the discrete token embedding insertion point.

## Current implementation

- Model: `enhance_joint_cfm/continuous_latent_cfm.py`
- Architecture name: `native_latent_cfm`
- Native Audio DLM hidden state: 768 dimensions
- Projector: `LayerNorm -> Linear(768,768) -> GELU -> Linear(768,512)`
- Original SenSE input: `[x_t (100), clean condition (100), noisy Mel (100), text (512)]`
- Original CFM backbone: 22 DiT layers, width 1024, 16 heads, `text_dim=512`
- Text position encoding and 4 ConvNeXt text blocks are reused for the projected
  continuous stream, exactly as for the original discrete embedding.
- Timestep/AdaLN, rotary positions, acoustic conditions, output head, and 10 s
  data pipeline are unchanged.

## Replacement configs

- `configs/transfusion/native_latent_cfm_cfm_only_20k40k_stage1.yaml`
- `configs/transfusion/native_latent_cfm_cfm_only_20k40k_stage2.yaml`
- `configs/transfusion/native_latent_cfm_joint_20k40k_stage1.yaml`
- `configs/transfusion/native_latent_cfm_joint_20k40k_stage2.yaml`

The CFM-only pair uses `ntp_weight=0, fm_weight=1`; the joint pair uses
`ntp_weight=1, fm_weight=1`. Both use `cond_drop_prob=0.2`, the original 20k/40k
schedule, and equal semantic/acoustic learning rates (`1e-4` in stage 1 and
`1.5e-5` in stage 2).

## Verification

In the Ascend CFM Docker image, a discrete-to-continuous equivalence smoke test
produced zero difference between the original DiT forward and
`forward_with_text_embedding` when given the original text embedding. A mock
Native DLM backward smoke completed for both CFM-only and joint losses, with
finite gradients in the semantic branch, projector, and acoustic branch.

## Ascend validation and formal runs (2026-11-24)

The local 4-NPU attempt failed before model execution because CANN rejected the
broadcast-only `[B,1,1,S]` mask. Expanding it to `[B,1,S,S]` caused the observed
memory blow-up. The production path therefore uses the existing TND packed
attention implementation in `enhance_dream/native_audio_dlm.py`, which removes
the dense square mask. Two VC 2-NPU one-update jobs completed with finite losses,
gradients, and W&B offline records; the TND joint job peaked at about 28.8 GiB
allocated per NPU.

Formal single-node 8-NPU jobs were then submitted with the same image and
absolute home mount:

- CFM-only: `job-179545158848767942880-chenguanyu` was canceled at the user's
  request after its first few updates; its partial output remains under
  `runs/native_latent_cfm_cfm_only_20k40k/stage1` for debugging.
- Semantic CE + CFM: `job-179545160457998215441-chenguanyu`, running on
  `szaic-mlops-npu-0003`; output
  `runs/native_latent_cfm_joint_20k40k/stage1|stage2`.

Both jobs use `20k_40k`, `frames_per_rank=38400`, dynamic batches with a 10 s
maximum, no internal microbatch splitting, and W&B offline tracking. Stage 1
uses semantic/acoustic LR `1e-4` with warmup `5000`; Stage 2 uses `1.5e-5` with
warmup `0`. Both have `cond_drop_prob=0.2`, `pred_condition_prob=0`, and equal
CFM/semantic loss weights where enabled. Training has no `cfg_strength`.

Stage 1 reached 20,000 updates; Stage 2 continuation and its historical
half-budget qualification are recorded in
[the 2026-11-26 continuation record](NATIVE_LATENT_CFM_STAGE2_RESUME_20261126.md).
