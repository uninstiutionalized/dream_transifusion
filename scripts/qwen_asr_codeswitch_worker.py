from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from qwen_asr import Qwen3ASRModel


def read_keyed(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, value = line.split(maxsplit=1)
            values[key] = value
    return values


def main() -> None:
    if len(sys.argv) != 6:
        raise SystemExit("usage: worker.py MANIFEST_DIR OUTPUT_JSONL MODEL_DIR JOB NUM_JOBS")
    manifest_dir, output_jsonl, model_dir, job_text, jobs_text = sys.argv[1:]
    job, jobs = int(job_text), int(jobs_text)
    manifest = Path(manifest_dir)
    wavs = read_keyed(manifest / "wav.scp")
    refs = read_keyed(manifest / "text")
    langs = read_keyed(manifest / "utt2lang")
    items = list(wavs.items())
    if not 1 <= job <= jobs <= len(items):
        raise ValueError((job, jobs, len(items)))
    begin = len(items) * (job - 1) // jobs
    end = len(items) * job // jobs
    items = items[begin:end]
    device = os.environ.get("QWEN_ASR_DEVICE", "npu:0")
    print(f"job={job}/{jobs} items={len(items)} device={device}", flush=True)
    model = Qwen3ASRModel.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map=device,
        max_inference_batch_size=1,
        max_new_tokens=256,
    )
    output = Path(output_jsonl)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for index, (utt_id, audio_path) in enumerate(items, 1):
            result = model.transcribe(audio=audio_path, language=None)[0]
            row = {
                "utt_id": utt_id,
                "audio_path": audio_path,
                "reference": refs[utt_id],
                "language_id": langs.get(utt_id, "auto"),
                "detected_language": result.language,
                "hypothesis": result.text,
                "model_tag": model_dir,
                "beam_size": None,
                "sample_rate": 16000,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if index == 1 or index % 25 == 0 or index == len(items):
                print(f"{job}/{jobs} {index}/{len(items)} {utt_id}", flush=True)


if __name__ == "__main__":
    main()
