#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aif", ".aiff"}

DEFAULT_CANDIDATES = {
    "clean_recommended": [
        "train/LSR/LibriTTS_R/train-clean-100",
        "train/LSR/LibriTTS_R/train-clean-360",
        "train/LSR/LibriTTS_R/train-other-500",
        "train/HSR/hifitts2_48k/wavs",
        "train/HSR/hi_fi_tts_v0/audio",
        "train/HSR/VCTK/wav48_silence_trimmed",
        "train/HSR/VB-Demand/clean_trainset",
    ],
    "noise": [
        "noisy_RIR/dns5_datasets_fullband/noise_fullband",
        "noisy_RIR/Demand/48k",
        "noisy_RIR/DESED/DESED-master/desed/data/soundbank/audio",
    ],
    "rir": [
        "noisy_RIR/RIRS_NOISES/real_rirs_isotropic_noises",
        "noisy_RIR/RIRS_NOISES/simulated_rirs",
        "noisy_RIR/gtu-rir/room-impulse-responses/gtu-rir/train",
    ],
    "not_directly_used": [
        "noisy_RIR/rir44k/RIR_44k",
    ],
}

def count_audio_files(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.suffix.lower() in AUDIO_EXTS)
    return sum(1 for item in path.rglob("*") if item.is_file() and item.suffix.lower() in AUDIO_EXTS)


def render_markdown(data_root: Path) -> str:
    lines = [
        "# Local dataset inventory",
        "",
        f"Data root: `{data_root}`",
        "",
        "Counts are recursive audio-file counts. Re-run with:",
        "",
        "```bash",
        "python scripts/scan_datasets.py --write DATASETS.md",
        "```",
        "",
    ]

    for group, rel_paths in DEFAULT_CANDIDATES.items():
        lines.append(f"## {group}")
        lines.append("")
        lines.append("| path | audio files | exists |")
        lines.append("| --- | ---: | --- |")
        for rel in rel_paths:
            path = data_root / rel
            count = count_audio_files(path)
            exists = "yes" if path.exists() else "no"
            lines.append(f"| `{rel}` | {count} | {exists} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan local Dream-GSR dataset candidates.")
    parser.add_argument("--data-root", default="/root/1_DATA/DATA_48k")
    parser.add_argument("--write", default=None, help="Optional markdown output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    markdown = render_markdown(Path(args.data_root).expanduser())
    if args.write:
        Path(args.write).write_text(markdown, encoding="utf-8")
    else:
        print(markdown, end="")


if __name__ == "__main__":
    main()
