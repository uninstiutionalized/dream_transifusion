#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/env.sh"

# Required paths. Override them before running, or edit these defaults.
CLEAN_AUDIO=${CLEAN_AUDIO:-"/root/1_DATA/VCTK/wav48_silence_trimmed"}
WAVTOKENIZER_CONFIG=${WAVTOKENIZER_CONFIG:-"${PROJECT_ROOT}/third_party/wavtokenizer/configs/wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml"}
WAVTOKENIZER_CKPT=${WAVTOKENIZER_CKPT:-"/root/1_CKPT/audio_codecs/wavtokenizer/WavTokenizer_small_320_24k_4096.ckpt"}
DREAM_PATH=${DREAM_PATH:-"/root/1_CKPT/models/Dream-v0-Base-7B"}
WAVLM_PATH=${WAVLM_PATH:-"/root/1_CKPT/models/wavlm-base-plus"}

# Optional online-degradation sources.
NOISE_AUDIO=${NOISE_AUDIO:-"/root/1_DATA/DATA_48k/restoration-assets/Demand"}
RIR_AUDIO=${RIR_AUDIO:-"/root/1_DATA/DATA_48k/restoration-assets/gtu-rir"}

# Training knobs.
RUN_NAME=${RUN_NAME:-"mel_wavlm_fusion_lora_online_degrade"}
OUTPUT_DIR=${OUTPUT_DIR:-"${PROJECT_ROOT}/runs/enhance_dream"}
DEVICE=${DEVICE:-"cuda"}
DTYPE=${DTYPE:-"bfloat16"}

# TRAIN_MODE controls what is trainable:
# - projector: feature extractors frozen; condition encoder trainable; Dream frozen except embeddings/audio head.
# - lora:      condition encoder trainable; Dream backbone trained through LoRA.
# - all:       condition encoder trainable; full Dream backbone trainable except frozen feature extractors/text head.
TRAIN_MODE=${TRAIN_MODE:-"lora"}

SAMPLE_RATE=${SAMPLE_RATE:-48000}
CODEC_SAMPLE_RATE=${CODEC_SAMPLE_RATE:-24000}
WAVLM_SAMPLE_RATE=${WAVLM_SAMPLE_RATE:-16000}
CONDITION_MODE=${CONDITION_MODE:-"mel_wavlm"}
SEMANTIC_BACKBONE=${SEMANTIC_BACKBONE:-"wavlm"}
FUSION_MODE=${FUSION_MODE:-"gated_mlp"}
MEL_N_FFT=${MEL_N_FFT:-2048}
MEL_HOP_LENGTH=${MEL_HOP_LENGTH:-640}
MEL_N_MELS=${MEL_N_MELS:-128}
AUDIO_CHANNELS=${AUDIO_CHANNELS:-1}
CLIP_SECONDS=${CLIP_SECONDS:-4}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-16}
NUM_WORKERS=${NUM_WORKERS:-4}
MAX_STEPS=${MAX_STEPS:-2000}
LR=${LR:-"1e-5"}
WEIGHT_DECAY=${WEIGHT_DECAY:-"0.0"}
SAVE_EVERY=${SAVE_EVERY:-500}
LOG_EVERY=${LOG_EVERY:-10}
SEED=${SEED:-42}
AUDIO_CODEBOOK_SIZE=${AUDIO_CODEBOOK_SIZE:-4096}
WAVTOKENIZER_BANDWIDTH_ID=${WAVTOKENIZER_BANDWIDTH_ID:-0}
MASK_PATTERN=${MASK_PATTERN:-"mixed"}
SPAN_MASK_MIN=${SPAN_MASK_MIN:-5}
SPAN_MASK_MAX=${SPAN_MASK_MAX:-50}
PROMPT_LIBRARY=${PROMPT_LIBRARY:-"${PROJECT_ROOT}/online_degrade_pairs/prompt_library.json"}
PROMPT_DROPOUT=${PROMPT_DROPOUT:-0.1}
PROMPT_GENERIC_PROB=${PROMPT_GENERIC_PROB:-0.1}
PROMPT_ALT_PROB=${PROMPT_ALT_PROB:-0.25}
PROMPT_PROFESSIONAL_PROB=${PROMPT_PROFESSIONAL_PROB:-0.2}
PROMPT_SCENE_PROB=${PROMPT_SCENE_PROB:-0.7}
USE_TEXT_PROMPT=${USE_TEXT_PROMPT:-1}

# LoRA knobs are used when TRAIN_MODE=lora.
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LORA_TARGET_MODULES=${LORA_TARGET_MODULES:-"all-linear"}

# Boolean feature flags: set to 0 to disable, 1 to enable.
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-1}
COMPILE=${COMPILE:-0}
PYTHON=${PYTHON:-"python"}
DISTRIBUTED=${DISTRIBUTED:-1}
NUM_PROCESSES=${NUM_PROCESSES:-4}
MIXED_PRECISION=${MIXED_PRECISION:-"no"}

train_args=(
  --clean-audio "${CLEAN_AUDIO}"
  --wavtokenizer-config "${WAVTOKENIZER_CONFIG}"
  --wavtokenizer-ckpt "${WAVTOKENIZER_CKPT}"
  --wavtokenizer-bandwidth-id "${WAVTOKENIZER_BANDWIDTH_ID}"
  --dream-path "${DREAM_PATH}"
  --wavlm-path "${WAVLM_PATH}"
  --wavlm-sample-rate "${WAVLM_SAMPLE_RATE}"
  --condition-mode "${CONDITION_MODE}"
  --semantic-backbone "${SEMANTIC_BACKBONE}"
  --fusion-mode "${FUSION_MODE}"
  --mel-n-fft "${MEL_N_FFT}"
  --mel-hop-length "${MEL_HOP_LENGTH}"
  --mel-n-mels "${MEL_N_MELS}"
  --audio-codebook-size "${AUDIO_CODEBOOK_SIZE}"
  --output-dir "${OUTPUT_DIR}"
  --run-name "${RUN_NAME}"
  --device "${DEVICE}"
  --dtype "${DTYPE}"
  --train-mode "${TRAIN_MODE}"
  --lora-r "${LORA_R}"
  --lora-alpha "${LORA_ALPHA}"
  --lora-dropout "${LORA_DROPOUT}"
  --lora-target-modules "${LORA_TARGET_MODULES}"
  --sample-rate "${SAMPLE_RATE}"
  --codec-sample-rate "${CODEC_SAMPLE_RATE}"
  --audio-channels "${AUDIO_CHANNELS}"
  --seconds "${CLIP_SECONDS}"
  --batch-size "${BATCH_SIZE}"
  --grad-accum-steps "${GRAD_ACCUM_STEPS}"
  --num-workers "${NUM_WORKERS}"
  --max-steps "${MAX_STEPS}"
  --lr "${LR}"
  --weight-decay "${WEIGHT_DECAY}"
  --save-every "${SAVE_EVERY}"
  --log-every "${LOG_EVERY}"
  --seed "${SEED}"
  --mixed-precision "${MIXED_PRECISION}"
  --mask-pattern "${MASK_PATTERN}"
  --span-mask-min "${SPAN_MASK_MIN}"
  --span-mask-max "${SPAN_MASK_MAX}"
  --prompt-library "${PROMPT_LIBRARY}"
  --prompt-dropout "${PROMPT_DROPOUT}"
  --prompt-generic-prob "${PROMPT_GENERIC_PROB}"
  --prompt-alt-prob "${PROMPT_ALT_PROB}"
  --prompt-professional-prob "${PROMPT_PROFESSIONAL_PROB}"
  --prompt-scene-prob "${PROMPT_SCENE_PROB}"
)

if [[ "${USE_TEXT_PROMPT}" != "1" ]]; then
  train_args+=(--no-text-prompt)
fi

if [[ "${GRADIENT_CHECKPOINTING}" == "1" ]]; then
  train_args+=(--gradient-checkpointing)
fi

if [[ "${COMPILE}" == "1" ]]; then
  train_args+=(--compile)
fi

if [[ -n "${NOISE_AUDIO}" ]]; then
  train_args+=(--noise-audio "${NOISE_AUDIO}")
fi

if [[ -n "${RIR_AUDIO}" ]]; then
  train_args+=(--rir-audio "${RIR_AUDIO}")
fi

echo "Running multicondition Dream fine-tuning:"
echo "  train_mode=${TRAIN_MODE} | condition=${CONDITION_MODE} | semantic=${SEMANTIC_BACKBONE} | fusion=${FUSION_MODE}"
echo "  source_sr=${SAMPLE_RATE} | codec_sr=${CODEC_SAMPLE_RATE} | mel_hop=${MEL_HOP_LENGTH} | mask=${MASK_PATTERN}"
echo "  distributed=${DISTRIBUTED} | num_processes=${NUM_PROCESSES} | mixed_precision=${MIXED_PRECISION}"
echo "  text_prompt=${USE_TEXT_PROMPT} | prompt_dropout=${PROMPT_DROPOUT} | prompt_alt=${PROMPT_ALT_PROB} | prompt_professional=${PROMPT_PROFESSIONAL_PROB} | prompt_scene=${PROMPT_SCENE_PROB}"
echo "  prompt_library=${PROMPT_LIBRARY}"
echo "  feature_extractors=frozen | condition_projectors_and_fusion=trainable"
if [[ "${TRAIN_MODE}" == "lora" ]]; then
  echo "  dream_backbone=LoRA (${LORA_TARGET_MODULES}, r=${LORA_R}, alpha=${LORA_ALPHA}, dropout=${LORA_DROPOUT})"
elif [[ "${TRAIN_MODE}" == "projector" ]]; then
  echo "  dream_backbone=frozen except token embeddings/output head"
else
  echo "  dream_backbone=fully trainable"
fi
if [[ "${DISTRIBUTED}" == "1" ]]; then
  cmd=("${PYTHON}" -m accelerate.commands.launch --num_processes "${NUM_PROCESSES}" --mixed_precision "${MIXED_PRECISION}" "${PROJECT_ROOT}/train.py" "${train_args[@]}")
else
  cmd=("${PYTHON}" "${PROJECT_ROOT}/train.py" "${train_args[@]}")
fi

printf ' %q' "${cmd[@]}"
echo

"${cmd[@]}"
