#!/usr/bin/env python3
"""Build a dual-style ASR JSONL manifest from a supported local corpus."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from online_degrade_pairs.asr_manifest import DATASET_READERS, build_asr_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_READERS))
    parser.add_argument("--root", required=True, type=Path, help="Corpus root in its native layout.")
    parser.add_argument("--out", required=True, type=Path, help="Output JSONL path.")
    parser.add_argument("--language", required=True, help="BCP-47-ish language code; ESD also accepts 'auto'.")
    parser.add_argument("--source", default=None, help="Source name stored in each row (defaults to --dataset).")
    parser.add_argument("--split", nargs="+", default=None, help="Split(s); dataset-specific train defaults are used when omitted.")
    parser.add_argument("--split-file", type=Path, default=None, help="Optional utterance-id allowlist for corpora without a standard split.")
    parser.add_argument("--min-seconds", type=float, default=0.1)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--audio-manifest", type=Path, default=None,
                        help="Pre-built filelist JSON (configs/manifests/*.json) to skip filesystem scanning.")
    parser.add_argument("--duration-index", type=Path, default=None,
                        help="Pre-scanned duration index JSON to skip reading audio headers.")
    args = parser.parse_args()

    if args.min_seconds < 0 or args.max_seconds <= args.min_seconds:
        parser.error("Require 0 <= --min-seconds < --max-seconds")
    if args.workers <= 0:
        parser.error("--workers must be positive")

    stats = build_asr_manifest(
        dataset=args.dataset,
        root=args.root,
        out_path=args.out,
        language=args.language,
        source=args.source,
        splits=args.split,
        split_file=args.split_file,
        min_seconds=args.min_seconds,
        max_seconds=args.max_seconds,
        workers=args.workers,
        audio_manifest=args.audio_manifest,
        duration_index=args.duration_index,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
