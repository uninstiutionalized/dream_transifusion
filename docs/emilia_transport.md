# Selected Emilia data for SenSE

The `sense_emilia_selected_20261005_transport` package contains clean Emilia
MP3 files selected with `dnsmos > 3.40`. The prepared dataset retains the original
metadata and extracted audio. On 2026-10-08, after successful verification, the
24 redundant transport archives were deleted at the user's request, releasing
536.22 GiB (575.76 GB). The remaining transport records and preparation logs
were consolidated into the final dataset:

```text
sense_emilia_selected_20261005/
  audio/{DE,EN,FR,JA,KO,ZH}/...
  metadata/                         # original metadata and provenance
  prepared/
    metadata/{DE,EN,FR,JA,KO,ZH}.jsonl  # audio_path rebased to this machine
    manifests/                      # root + relative files, consumed by loaders
    duration_index/                 # matching keys for LLM duration buckets
    emilia_en_zh.yaml                # LLM; same language scope as base configs
    emilia_all_languages.yaml        # LLM; all six transported languages
    emilia_en_zh_24k.yaml            # CFM; only source rates >= 24 kHz
    emilia_all_languages_24k.yaml
    audit/                          # machine-readable verification results
  _prepare/archives/                # SHA256 receipts and extracted member lists
  _prepare/transport/               # original transport README, checksums, counts
  _prepare/logs/                    # preparation logs
```

The data inventory YAML files are generated only after extraction, metadata,
audio, and degradation-asset audits pass. All clean-source weights are utterance
counts, so every eligible utterance has equal sampling probability. The new
configs select EN/ZH by default; the other four languages remain available.
CFM sources are split by their verified MP3 sample rate, avoiding a full header
rescan at every training startup. Audio stays in its original MP3 format;
resampling, mono conversion, and cropping happen in the existing data loaders.

The full audit found 216 source metadata durations differing from their MP3
headers by more than 50 ms (maximum 0.791 seconds). Every affected file was
fully decoded before correcting its prepared JSONL `duration` and duration
index. `original_duration` retains the source value; original metadata and
audio are preserved. `prepared/audit/duration_corrections.json` lists all
corrections, and `audio_audit_before_duration_repair.json` records the initial
findings. Other duration differences of at most 50 ms retain the metadata value.

## Use with the existing online training paths

From the SenSE repository, in an environment with the training dependencies:

```bash
export SENSE_EMILIA_ROOT=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005
export SENSE_WHISPER_CHECKPOINT=/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/whisper/large-v3.pt

accelerate launch -m sense.train.train_llm_online \
  --config-name SenSE_LLM_Emilia_16k_Stage1 \
  model.arch.encoder_path="$SENSE_WHISPER_CHECKPOINT"

# After Stage 1 reaches 50,000 updates:
accelerate launch -m sense.train.train_llm_online \
  --config-name SenSE_LLM_Emilia_16k_Stage2 \
  model.arch.encoder_path="$SENSE_WHISPER_CHECKPOINT"

accelerate launch -m sense.train.train_cfm_enhancement \
  --config-name SenSE_CFM_Emilia_24k_FT

# Or use random initialization for the CFM:
accelerate launch -m sense.train.train_cfm_enhancement \
  --config-name SenSE_CFM_Emilia_24k_Scratch
```

For all six languages, override
`data.data_config="$SENSE_EMILIA_ROOT/prepared/emilia_all_languages.yaml"`
for LLM training, or use `emilia_all_languages_24k.yaml` for CFM training.
Model weights and device support remain prerequisites of the training entry
points. DataLoader verification does not constitute a model-training test.

## Compatibility and differences

- **Offline base training:** `CustomDataset` requires `audio_path`,
  `degraded_audio_path`, `duration`, and `audio_token`, stored in `raw.arrow`
  (or a Hugging Face dataset directory), plus `duration.json`. The transport
  contains clean audio and metadata, but neither degraded pairs nor S3 codes.
  It cannot be pointed directly at `train_llm.py` / `train_cfm.py`.
- **Online training:** the generated inventories work with
  `train_llm_online.py` / `train_cfm_enhancement.py`. The existing loaders create
  degraded audio and the training batch processors extract clean S3 codes
  online. The required tokenizer is **speech_tokenizer_v1, 50 Hz, 4096 codes**.
  `code/` in the transport package contains Python source, not speech tokens.
- **Original preprocessing:** `prepare_emilia_se.py` has extra speaker,
  character, repetition, and 0.4–30 second filters beyond DNSMOS selection.
  `prepared/audit/original_preparer_comparison.json` records their effect.
  Those rules exclude 7,692 EN and 46,780 ZH records (295.46 hours combined),
  leaving 8,139,243 EN/ZH utterances and 22,523.82 hours.
  Conversion retains the source selection; it does not silently remove these
  records. Online training crops to at most 10 seconds, including the two
  Chinese metadata records slightly longer than 30 seconds.
- **Current online data mix:** the previous LLM experiment uses LibriTTS-R,
  DNS clean speech, VCTK, AISHELL-3, MLS, and other sources. This new config
  intentionally uses Emilia as its clean pool. The original configs remain
  separate. The LLM degradation pools retain the existing seven noise sources
  and DNS RIRs; CFM uses the existing DNS + DEMAND noise mix and DNS RIRs.
- **Paper reproduction:** [SenSE §4.1](https://arxiv.org/html/2509.24708v1#S4.SS1)
  describes approximately 22,000 hours of Emilia, DEMAND/ESC-50/DNS noise
  (approximately 700 hours), and OpenSLR26/28 RIRs. This package contains
  23,674.42 hours across six languages; EN/ZH account for 22,819.29 hours.
  There is no published exact training-utterance list in this repository to
  establish identical membership. ESC-50 is absent from the configured local
  pools. DNS RIR paths include both SLR26 and SLR28. The current online V2
  degradation policy also differs from the paper's Appendix B.2 recipe.

The local baseline inventory was also checked independently: all 2,148,082
clean files across 18 sources, 136,092 noise files across seven sources, and
60,248 RIR files exist and are nonempty. This verifies local asset availability;
it does not make the new Emilia clean pool identical to that earlier experiment.

At preparation time, the default `src/sense/checkpoints/whisper/large-v3.pt`
path is absent in this checkout. The local Whisper checkpoint is at
`/aistor/sjtu/hpc_stor01/home/chenguanyu/checkpoints/whisper/large-v3.pt`; pass it
as `model.arch.encoder_path=...` for LLM training. The configured S3 directory
contains `speech_tokenizer_v1.onnx`; the Python `s3tokenizer.load_model` training
path also needs its PyTorch model and may download it. These model assets are
separate from the transported speech dataset.

## Reproduce preparation and verification

The extraction commands below describe preparation from a newly supplied
transport package. The local `_transport` directory and its archives have
already been removed. To recheck the existing dataset, use
`--transport "$SENSE_EMILIA_ROOT/_prepare/transport"` with
`audit_emilia_audio.py`; its archive inventories and extraction receipts remain
available. The cleanup inventory is `prepared/audit/archive_cleanup.json`.

These commands only require Python, GNU tar, zstd, NumPy, SoundFile, and PyYAML;
actual DataLoader checks additionally need the project dependencies.

```bash
export SENSE_EMILIA_ROOT=/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/dataset/sense_emilia_selected_20261005
export SENSE_EMILIA_TRANSPORT="${SENSE_EMILIA_ROOT}_transport"

python scripts/extract_emilia_transport.py \
  --transport "$SENSE_EMILIA_TRANSPORT" --destination "$SENSE_EMILIA_ROOT" --workers 8
python scripts/prepare_emilia_transport.py --root "$SENSE_EMILIA_ROOT"
python scripts/prepare_emilia_transport.py --root "$SENSE_EMILIA_ROOT" --legacy-filter-audit-only
python scripts/audit_emilia_audio.py \
  --transport "$SENSE_EMILIA_TRANSPORT" --root "$SENSE_EMILIA_ROOT" --workers 8

# If that audit reports duration discrepancies, decode and correct them, then
# rerun the audit using its cached full-header checks:
python scripts/repair_emilia_durations.py --root "$SENSE_EMILIA_ROOT"
python scripts/audit_emilia_audio.py \
  --transport "$SENSE_EMILIA_TRANSPORT" --root "$SENSE_EMILIA_ROOT" --workers 8
python scripts/configure_emilia_training.py \
  --root "$SENSE_EMILIA_ROOT" --dream-gsr-root ../dream-gsr --audit-sources-only
python scripts/configure_emilia_training.py \
  --root "$SENSE_EMILIA_ROOT" --dream-gsr-root ../dream-gsr
```

Archive extraction and audio verification keep receipts for resuming an
interrupted preparation. A receipt assumes files have not been modified after
the recorded check; remove the relevant audit receipt when intentionally
rechecking modified data. SHA256 covers every compressed archive, metadata
checks reconcile every row, and audio checks examine every MP3 header and
uniformly sample complete waveform decoding within every audio archive.
