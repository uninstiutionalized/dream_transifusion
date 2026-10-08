#!/usr/bin/env python3
"""Audit one runtime ASR manifest source after online filtering and loading."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from online_degrade_pairs.asr_prompt_sampler import ASRPromptSampler
from online_degrade_pairs.asr_sources import ASRManifestSource


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--name", default=None)
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--audio-channels", type=int, default=1, choices=(1, 2))
    parser.add_argument("--min-seconds", type=float, default=0.1)
    parser.add_argument("--max-seconds", type=float, default=15.0)
    parser.add_argument("--bucket-boundaries-sec", type=float, nargs="+", default=[3, 6, 10, 15])
    parser.add_argument("--written-probability", type=float, default=0.5)
    parser.add_argument("--degradation-mode", choices=("none", "shared"), default="shared")
    parser.add_argument("--language", default=None, help="Optional language override.")
    parser.add_argument("--audio-root", type=Path, default=None)
    parser.add_argument("--prompt-library", type=Path, default=None)
    parser.add_argument("--samples-per-bucket", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    prompt_kwargs = {} if args.prompt_library is None else {"library_path": args.prompt_library}
    source = ASRManifestSource(
        name=args.name or args.manifest.stem,
        manifest=args.manifest,
        weight=1.0,
        sample_rate=args.sample_rate,
        audio_channels=args.audio_channels,
        max_seconds=args.max_seconds,
        min_seconds=args.min_seconds,
        bucket_boundaries_sec=args.bucket_boundaries_sec,
        written_probability=args.written_probability,
        degradation_mode=args.degradation_mode,
        language=args.language,
        audio_root=args.audio_root,
        prompt_sampler=ASRPromptSampler(**prompt_kwargs),
    )
    print(json.dumps(source.summary(), ensure_ascii=False, indent=2))

    for bucket_id, indices in enumerate(source.bucket_indices):
        for sample_number in range(min(args.samples_per_bucket, len(indices))):
            sample = source.sample_from_bucket(bucket_id)
            metadata = sample["metadata"]
            preview = {
                "bucket_id": bucket_id,
                "sample_number": sample_number,
                "utterance_id": metadata["utterance_id"],
                "source": metadata["source_name"],
                "language": sample["language"],
                "manifest_duration": metadata["manifest_duration"],
                "actual_duration": metadata["duration_seconds"],
                "waveform_shape": list(sample["clean"].shape),
                "transcript_style": sample["transcript_style"],
                "degradation_mode": metadata["degradation_mode"],
                "prompt": sample.get("prompt"),
                "transcript": sample["transcript"],
            }
            print(json.dumps(preview, ensure_ascii=False))


if __name__ == "__main__":
    main()
