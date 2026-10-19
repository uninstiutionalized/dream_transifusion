#!/usr/bin/env python3
"""Compare oracle-run token caches against fresh CPU/NPU S3 extraction."""
import argparse
import json
from pathlib import Path
import sys

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enhance_dream.device import resolve_device, set_device
from enhance_dream.inference import _fit_restored_length, _resample_waveform
from enhance_dream.s3tokenizer_target import S3TokenizerTarget


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional report path; must not already exist")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = set_device(resolve_device("npu:0"))
    cpu = S3TokenizerTarget(device="cpu", sample_rate=16000)
    npu = S3TokenizerTarget(device=device, sample_rate=16000)
    selected = {"fileid_664", "fileid_91", "fileid_213"}
    rows = [row for path in sorted(args.run_root.glob("clean_s3_shard*.json"))
            for row in json.loads(path.read_text()) if row["id"] in selected]
    assert {row["id"] for row in rows} == selected
    results = []
    for row in rows:
        audio, sr = sf.read(row["clean"], dtype="float32", always_2d=True)
        wave = _resample_waveform(torch.from_numpy(audio.mean(axis=1)), sr, 16000)
        wave = _fit_restored_length(wave, row["total16"])
        for chunk in row["chunks"]:
            start, valid = chunk["start16"], chunk["valid16"]
            window = wave[start:start + valid].unsqueeze(0)
            c, cl = cpu.encode_wav_with_lengths(window, sample_rate=16000)
            n, nl = npu.encode_wav_with_lengths(window, sample_rate=16000)
            expected = torch.tensor(chunk["codes"], dtype=torch.long)
            c, n = c[0, :int(cl[0])].cpu(), n[0, :int(nl[0])].cpu()
            assert c.shape == n.shape == expected.shape
            record = dict(id=row["id"], start16=start, tokens=c.numel(),
                          cpu_vs_npu_mismatches=int((c != n).sum()),
                          cached_vs_cpu_mismatches=int((expected != c).sum()),
                          cached_vs_npu_mismatches=int((expected != n).sum()))
            results.append(record)
            print(json.dumps(record), flush=True)
    report = dict(model="speech_tokenizer_v1", dtype="float32", samples=3,
                  total_tokens=sum(r["tokens"] for r in results), windows=results)
    output = args.output or (args.run_root / "token_parity_smoke.json")
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print("TOKEN_PARITY_COMPLETE", str(output), flush=True)


if __name__ == "__main__":
    main()
