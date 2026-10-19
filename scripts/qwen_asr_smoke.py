from __future__ import annotations

import sys

import torch
import torch_npu  # noqa: F401

from qwen_asr import Qwen3ASRModel


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: qwen_asr_smoke.py MODEL_DIR AUDIO")
    model_path, audio_path = sys.argv[1:]
    print(f"torch={torch.__version__} npu={torch.npu.is_available()}", flush=True)
    model = Qwen3ASRModel.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="npu:0",
        max_inference_batch_size=1,
        max_new_tokens=256,
    )
    results = model.transcribe(audio=audio_path, language=None)
    for item in results:
        print(f"LANG={item.language}", flush=True)
        print(f"TEXT={item.text}", flush=True)


if __name__ == "__main__":
    main()
