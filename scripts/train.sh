#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/env.sh"

CONFIG=${CONFIG:-"${PROJECT_ROOT}/configs/train_local.yaml"}
PYTHON=${PYTHON:-"python3"}
DISTRIBUTED=${DISTRIBUTED:-1}
NUM_PROCESSES=${NUM_PROCESSES:-8}
MIXED_PRECISION=${MIXED_PRECISION:-"no"}
PREBUILD_FILELIST_CACHE=${PREBUILD_FILELIST_CACHE:-1}
CHECK_GPUS=${CHECK_GPUS:-1}
MIN_FREE_GPU_MB=${MIN_FREE_GPU_MB:-20000}

train_args=(--config "${CONFIG}")

append_arg() {
  local flag=$1
  local value=$2
  if [[ -n "${value}" ]]; then
    train_args+=("${flag}" "${value}")
  fi
}

append_path_list() {
  local flag=$1
  local value=$2
  if [[ -z "${value}" ]]; then
    return
  fi

  train_args+=("${flag}")
  local old_ifs=${IFS}
  IFS=':'
  read -r -a paths <<< "${value}"
  IFS=${old_ifs}
  for path in "${paths[@]}"; do
    if [[ -n "${path}" ]]; then
      train_args+=("${path}")
    fi
  done
}

# Optional environment overrides. Multiple path lists are colon-separated.
append_path_list --clean-audio "${CLEAN_AUDIO:-}"
append_path_list --noise-audio "${NOISE_AUDIO:-}"
append_path_list --rir-audio "${RIR_AUDIO:-}"
append_path_list --valid-clean-audio "${VALID_CLEAN_AUDIO:-}"

append_arg --wavtokenizer-config "${WAVTOKENIZER_CONFIG:-}"
append_arg --wavtokenizer-ckpt "${WAVTOKENIZER_CKPT:-}"
append_arg --wavtokenizer-bandwidth-id "${WAVTOKENIZER_BANDWIDTH_ID:-}"
append_arg --dream-path "${DREAM_PATH:-}"
append_arg --wavlm-path "${WAVLM_PATH:-}"
append_arg --wavlm-sample-rate "${WAVLM_SAMPLE_RATE:-}"

append_arg --run-name "${RUN_NAME:-}"
append_arg --output-dir "${OUTPUT_DIR:-}"
append_arg --resume "${RESUME:-}"
append_arg --device "${DEVICE:-}"
append_arg --dtype "${DTYPE:-}"
append_arg --trainable-param-dtype "${TRAINABLE_PARAM_DTYPE:-}"
append_arg --train-mode "${TRAIN_MODE:-}"
append_arg --sample-rate "${SAMPLE_RATE:-}"
append_arg --codec-sample-rate "${CODEC_SAMPLE_RATE:-}"
append_arg --audio-channels "${AUDIO_CHANNELS:-}"
append_arg --seconds "${CLIP_SECONDS:-}"
append_arg --batch-size "${BATCH_SIZE:-}"
append_arg --grad-accum-steps "${GRAD_ACCUM_STEPS:-}"
append_arg --num-workers "${NUM_WORKERS:-}"
append_arg --filelist-cache-dir "${FILELIST_CACHE_DIR:-}"
append_arg --valid-every "${VALID_EVERY:-}"
append_arg --valid-batches "${VALID_BATCHES:-}"
append_arg --valid-batch-size "${VALID_BATCH_SIZE:-}"
append_arg --valid-num-workers "${VALID_NUM_WORKERS:-}"
append_arg --valid-mask-ratio "${VALID_MASK_RATIO:-}"
append_arg --max-steps "${MAX_STEPS:-}"
append_arg --lr "${LR:-}"
append_arg --lr-schedule "${LR_SCHEDULE:-}"
append_arg --warmup-steps "${WARMUP_STEPS:-}"
append_arg --min-lr-ratio "${MIN_LR_RATIO:-}"
append_arg --weight-decay "${WEIGHT_DECAY:-}"
append_arg --save-every "${SAVE_EVERY:-}"
append_arg --log-every "${LOG_EVERY:-}"
append_arg --progress-every "${PROGRESS_EVERY:-}"
append_arg --seed "${SEED:-}"
append_arg --mixed-precision "${MIXED_PRECISION}"
append_arg --ddp-timeout-minutes "${DDP_TIMEOUT_MINUTES:-}"
case "${DDP_INIT_SYNC:-}" in
  1|true|TRUE|yes|YES|on|ON) train_args+=(--ddp-init-sync) ;;
  0|false|FALSE|no|NO|off|OFF) train_args+=(--no-ddp-init-sync) ;;
  "") ;;
  *) echo "DDP_INIT_SYNC must be one of 1/0/true/false/yes/no/on/off" >&2; exit 2 ;;
esac

append_arg --condition-mode "${CONDITION_MODE:-}"
append_arg --semantic-backbone "${SEMANTIC_BACKBONE:-}"
append_arg --fusion-mode "${FUSION_MODE:-}"
append_arg --condition-time-mode "${CONDITION_TIME_MODE:-}"
append_arg --condition-rate-hz "${CONDITION_RATE_HZ:-}"
append_arg --fusion-hidden-size "${FUSION_HIDDEN_SIZE:-}"
append_arg --fusion-num-layers "${FUSION_NUM_LAYERS:-}"
append_arg --fusion-num-heads "${FUSION_NUM_HEADS:-}"
append_arg --fusion-ffn-size "${FUSION_FFN_SIZE:-}"
append_arg --condition-dropout "${CONDITION_DROPOUT:-}"
append_arg --mel-n-fft "${MEL_N_FFT:-}"
append_arg --mel-hop-length "${MEL_HOP_LENGTH:-}"
append_arg --mel-n-mels "${MEL_N_MELS:-}"
append_arg --audio-codebook-size "${AUDIO_CODEBOOK_SIZE:-}"

append_arg --mask-pattern "${MASK_PATTERN:-}"
append_arg --mask-ratio-min "${MASK_RATIO_MIN:-}"
append_arg --mask-ratio-max "${MASK_RATIO_MAX:-}"
append_arg --mask-full-prob "${MASK_FULL_PROB:-}"
append_arg --mask-schedule "${MASK_SCHEDULE:-}"
append_arg --span-mask-min "${SPAN_MASK_MIN:-}"
append_arg --span-mask-max "${SPAN_MASK_MAX:-}"

append_arg --noise-prob "${NOISE_PROB:-}"
append_arg --reverb-prob "${REVERB_PROB:-}"
append_arg --clip-prob "${CLIP_PROB:-}"
append_arg --lowpass-prob "${LOWPASS_PROB:-}"
append_arg --downsample-prob "${DOWNSAMPLE_PROB:-}"
append_arg --dynamic-eq-prob "${DYNAMIC_EQ_PROB:-}"
append_arg --snr-min "${SNR_MIN:-}"
append_arg --snr-max "${SNR_MAX:-}"
append_arg --clip-min "${CLIP_MIN:-}"
append_arg --clip-max "${CLIP_MAX:-}"
append_arg --max-degradations "${MAX_DEGRADATIONS:-}"
append_path_list --lowpass-cutoffs "${LOWPASS_CUTOFFS:-}"
append_path_list --downsample-rates "${DOWNSAMPLE_RATES:-}"

append_arg --prompt-library "${PROMPT_LIBRARY:-}"
append_arg --prompt-dropout "${PROMPT_DROPOUT:-}"
append_arg --prompt-generic-prob "${PROMPT_GENERIC_PROB:-}"
append_arg --prompt-alt-prob "${PROMPT_ALT_PROB:-}"
append_arg --prompt-professional-prob "${PROMPT_PROFESSIONAL_PROB:-}"
append_arg --prompt-scene-prob "${PROMPT_SCENE_PROB:-}"

append_arg --lora-r "${LORA_R:-}"
append_arg --lora-alpha "${LORA_ALPHA:-}"
append_arg --lora-dropout "${LORA_DROPOUT:-}"
append_arg --lora-target-modules "${LORA_TARGET_MODULES:-}"

append_arg --report-to "${REPORT_TO:-}"
append_arg --wandb-project "${WANDB_PROJECT:-}"
append_arg --wandb-entity "${WANDB_ENTITY:-}"
append_arg --wandb-mode "${WANDB_MODE:-}"
append_path_list --wandb-tags "${WANDB_TAGS:-}"

if [[ "${USE_TEXT_PROMPT:-1}" != "1" ]]; then
  train_args+=(--no-text-prompt)
fi

if [[ "${REFRESH_FILELIST_CACHE:-0}" == "1" ]]; then
  train_args+=(--refresh-filelist-cache)
fi

if [[ "${GRADIENT_CHECKPOINTING:-}" == "1" ]]; then
  train_args+=(--gradient-checkpointing)
fi

if [[ "${COMPILE:-0}" == "1" ]]; then
  train_args+=(--compile)
fi

if [[ "${DEBUG_PARAMETERS:-0}" == "1" ]]; then
  train_args+=(--debug-parameters)
fi

echo "Running Dream-GSR training:"
echo "  config=${CONFIG}"
echo "  distributed=${DISTRIBUTED} | num_processes=${NUM_PROCESSES} | mixed_precision=${MIXED_PRECISION}"
echo "  override clean=${CLEAN_AUDIO:-<config>} | noise=${NOISE_AUDIO:-<config>} | rir=${RIR_AUDIO:-<config>}"
echo "  wandb report_to=${REPORT_TO:-<config>} | project=${WANDB_PROJECT:-<config>} | mode=${WANDB_MODE:-<config>}"

if [[ "${CHECK_GPUS}" == "1" && "${DISTRIBUTED}" == "1" ]]; then
  echo "Checking selected GPU memory before launch:"
  "${PYTHON}" "${PROJECT_ROOT}/scripts/check_gpus.py" \
    --num-processes "${NUM_PROCESSES}" \
    --min-free-mb "${MIN_FREE_GPU_MB}"
fi

if [[ "${PREBUILD_FILELIST_CACHE}" == "1" ]]; then
  cache_args=(--config "${CONFIG}")
  if [[ "${REFRESH_FILELIST_CACHE:-0}" == "1" ]]; then
    cache_args+=(--refresh)
  fi
  echo "Prebuilding filelist cache before launch:"
  "${PYTHON}" "${PROJECT_ROOT}/scripts/prebuild_filelist_cache.py" "${cache_args[@]}"
fi

if [[ "${DISTRIBUTED}" == "1" ]]; then
  cmd=("${PYTHON}" -m accelerate.commands.launch --num_processes "${NUM_PROCESSES}" --mixed_precision "${MIXED_PRECISION}" "${PROJECT_ROOT}/train.py" "${train_args[@]}")
else
  cmd=("${PYTHON}" "${PROJECT_ROOT}/train.py" "${train_args[@]}")
fi

printf ' %q' "${cmd[@]}"
echo

"${cmd[@]}"
