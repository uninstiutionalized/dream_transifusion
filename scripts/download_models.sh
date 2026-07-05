#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/env.sh"

CKPT_ROOT=${CKPT_ROOT:-"/home/qh/WorkPlace/qh/1_CKPT"}
HF_CLI=${HF_CLI:-"hf"}
export HF_HOME=${HF_HOME:-"/home/qh/WorkPlace/qh/hf_cache"}
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-60}
export HF_HUB_ETAG_TIMEOUT=${HF_HUB_ETAG_TIMEOUT:-30}
unset HF_HUB_ENABLE_HF_TRANSFER

DREAM_REPO=${DREAM_REPO:-"Dream-org/Dream-v0-Base-7B"}
WAVLM_REPO=${WAVLM_REPO:-"microsoft/wavlm-base-plus"}
WAVTOKENIZER_REPO=${WAVTOKENIZER_REPO:-"novateur/WavTokenizer-large-speech-75token"}

DREAM_DIR=${DREAM_DIR:-"${CKPT_ROOT}/models/Dream-v0-Base-7B"}
WAVLM_DIR=${WAVLM_DIR:-"${CKPT_ROOT}/models/wavlm-base-plus"}
WAVTOKENIZER_DIR=${WAVTOKENIZER_DIR:-"${CKPT_ROOT}/WavTokenizer-large-speech-75token"}
WAVTOKENIZER_FILE=${WAVTOKENIZER_FILE:-"wavtokenizer_large_speech_320_v2.ckpt"}
DOWNLOAD_ATTEMPTS=${DOWNLOAD_ATTEMPTS:-3}

DREAM_FILES=(
  ".gitattributes"
  "README.md"
  "added_tokens.json"
  "config.json"
  "configuration_dream.py"
  "generation_config.json"
  "generation_utils.py"
  "merges.txt"
  "model.safetensors.index.json"
  "modeling_dream.py"
  "special_tokens_map.json"
  "tokenization_dream.py"
  "tokenizer_config.json"
  "vocab.json"
  "model-00001-of-00004.safetensors"
  "model-00002-of-00004.safetensors"
  "model-00003-of-00004.safetensors"
  "model-00004-of-00004.safetensors"
)

WAVLM_FILES=(
  ".gitattributes"
  "README.md"
  "config.json"
  "preprocessor_config.json"
  "pytorch_model.bin"
)

have_dream_weights() {
  [[ -d "${DREAM_DIR}" ]] || return 1
  [[ -s "${DREAM_DIR}/model-00001-of-00004.safetensors" ]] || return 1
  [[ -s "${DREAM_DIR}/model-00002-of-00004.safetensors" ]] || return 1
  [[ -s "${DREAM_DIR}/model-00003-of-00004.safetensors" ]] || return 1
  [[ -s "${DREAM_DIR}/model-00004-of-00004.safetensors" ]] || return 1
}

have_wavlm_weights() {
  [[ -d "${WAVLM_DIR}" ]] || return 1
  [[ -s "${WAVLM_DIR}/pytorch_model.bin" ]] || return 1
}

endpoint_base() {
  local endpoint=${HF_ENDPOINT:-"https://huggingface.co"}
  echo "${endpoint%/}"
}

download_with_hf() {
  local repo=$1
  local filename=$2
  local out_dir=$3
  mkdir -p "${out_dir}"
  "${HF_CLI}" download "${repo}" "${filename}" --local-dir "${out_dir}"
}

download_with_url() {
  local repo=$1
  local filename=$2
  local out_dir=$3
  local url
  url="$(endpoint_base)/${repo}/resolve/main/${filename}"
  mkdir -p "${out_dir}"

  if command -v aria2c >/dev/null 2>&1; then
    aria2c --continue=true --max-connection-per-server=8 --split=8 --min-split-size=1M \
      --file-allocation=none --dir="${out_dir}" --out="${filename}" "${url}"
  elif command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 5 --retry-delay 3 --connect-timeout 20 -C - \
      -o "${out_dir}/${filename}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -c -O "${out_dir}/${filename}" "${url}"
  else
    echo "No downloader found for direct URL fallback. Install aria2c, curl, or wget." >&2
    return 1
  fi
}

download_file() {
  local repo=$1
  local filename=$2
  local out_dir=$3
  local path="${out_dir}/${filename}"
  local attempt

  if [[ -s "${path}" ]]; then
    echo "OK: ${path}"
    return 0
  fi

  if command -v "${HF_CLI}" >/dev/null 2>&1; then
    for attempt in $(seq 1 "${DOWNLOAD_ATTEMPTS}"); do
      echo "Downloading ${repo}/${filename} with hf (${attempt}/${DOWNLOAD_ATTEMPTS})"
      if download_with_hf "${repo}" "${filename}" "${out_dir}"; then
        [[ -s "${path}" ]] && return 0
      fi
      sleep 2
    done
  else
    echo "HF CLI not found: ${HF_CLI}; skipping hf download attempt"
  fi

  echo "hf failed for ${repo}/${filename}; trying direct resolve URL"
  for attempt in $(seq 1 "${DOWNLOAD_ATTEMPTS}"); do
    echo "Downloading ${repo}/${filename} with URL fallback (${attempt}/${DOWNLOAD_ATTEMPTS})"
    if download_with_url "${repo}" "${filename}" "${out_dir}"; then
      [[ -s "${path}" ]] && return 0
    fi
    sleep 2
  done

  echo "Failed to download ${repo}/${filename}" >&2
  return 1
}

download_file_set() {
  local repo=$1
  local out_dir=$2
  shift 2
  local filename
  mkdir -p "${out_dir}"
  for filename in "$@"; do
    download_file "${repo}" "${filename}" "${out_dir}"
  done
}

echo "HF_HOME=${HF_HOME}"
echo "HF_ENDPOINT=${HF_ENDPOINT:-<default>}"
echo "HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET}"
echo "HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT}"
echo "HF_HUB_ETAG_TIMEOUT=${HF_HUB_ETAG_TIMEOUT}"
echo "CKPT_ROOT=${CKPT_ROOT}"

if have_dream_weights; then
  echo "Dream weights OK: ${DREAM_DIR}"
else
  echo "Downloading Dream files one by one: ${DREAM_REPO}"
  download_file_set "${DREAM_REPO}" "${DREAM_DIR}" "${DREAM_FILES[@]}"
fi

if have_wavlm_weights; then
  echo "WavLM weights OK: ${WAVLM_DIR}"
else
  echo "Downloading WavLM files one by one: ${WAVLM_REPO}"
  download_file_set "${WAVLM_REPO}" "${WAVLM_DIR}" "${WAVLM_FILES[@]}"
fi

if [[ -s "${WAVTOKENIZER_DIR}/${WAVTOKENIZER_FILE}" ]]; then
  echo "WavTokenizer checkpoint OK: ${WAVTOKENIZER_DIR}/${WAVTOKENIZER_FILE}"
else
  echo "Downloading WavTokenizer checkpoint: ${WAVTOKENIZER_REPO}/${WAVTOKENIZER_FILE}"
  download_file "${WAVTOKENIZER_REPO}" "${WAVTOKENIZER_FILE}" "${WAVTOKENIZER_DIR}"
fi

echo
echo "Final check:"
have_dream_weights && echo "  Dream: OK" || echo "  Dream: missing weights"
have_wavlm_weights && echo "  WavLM: OK" || echo "  WavLM: missing weights"
[[ -s "${WAVTOKENIZER_DIR}/${WAVTOKENIZER_FILE}" ]] && echo "  WavTokenizer: OK" || echo "  WavTokenizer: missing checkpoint"
