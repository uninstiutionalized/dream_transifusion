# V2 scene-based degradation pipeline

V2 is opt-in and leaves the legacy `AudioDegrader` behavior unchanged. It samples a
serializable scene plan first, then executes that plan with the existing audio effects.

## Dependencies

Policy sampling and auditing require Python and PyYAML. Waveform execution uses the
repository's existing PyTorch, torchaudio, and soundfile dependencies. MP3/Opus/Vorbis
profiles additionally require a libsndfile build that supports those codecs; mu-law and
quantized PCM profiles do not.

## Two hard-separated stages

Stage 1 emphasizes recoverable environmental and device degradations:

```bash
python train.py --config configs/train_varlen_s3_sense_v2_stage1.yaml
```

Stage 2 continues from the Stage 1 checkpoint and introduces an 8% URGENT-style hard
tail, more communication degradation, and more noise/RIR layered onto device distortion:

```bash
python train.py \
  --config configs/train_varlen_s3_sense_v2_stage2.yaml \
  --resume runs/train_s3_sense_v2_stage1_balanced/latest.pt
```

Stage 1 ends at step 50,000. Stage 2 resumes that absolute step and ends at step
150,000, with its LR schedule restarting at step 50,000. Thus Stage 2 contributes
100,000 optimizer steps focused on larger and more compound changes.

`environmental` always contains noise and uses RIR in roughly 45% (Stage 1) or
50% (Stage 2) of its variants. Device and communication are treated as the primary
distortion label rather than acoustically isolated scenes: in Stage 1, roughly 50%
of each also contains noise and 15% contains noise plus RIR; Stage 2 raises those
fractions to roughly 70% and 30%. Pure device/communication variants remain present
so the model can still learn those distortion types in isolation.

## Policy audit

The audit command samples plans only; it does not load an enhancement model or audio:

```bash
python scripts/audit_degradation_policy.py \
  --config configs/degradation/v2_stage1_balanced.yaml \
  --num-samples 100000

python scripts/audit_degradation_policy.py \
  --config configs/degradation/v2_stage2_hard.yaml \
  --num-samples 100000
```

The report includes scenario, difficulty, effect-count, individual-effect, SNR, and
packet-loss distributions, plus an invalid-plan count.

## Frozen validation

Training plans remain random. Validation plans use a stable hash of
`degradation_seed`, source name, path, crop offset, and valid length. The selected
scene, effect parameters, noise/RIR selection, packet locations, and restoration prompt
therefore remain stable across validation runs.

Every V2 sample retains legacy `degrade_info` fields such as `applied`, `snr_db`, and
`packet_loss_rate`, and adds `pipeline_version`, `scenario`, `difficulty`, `plan_seed`,
and the full `degradation_plan`.
