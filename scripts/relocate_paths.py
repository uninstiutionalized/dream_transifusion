"""Relocate runtime paths without moving weights or rewriting experiment results."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
ACCOUNT_ROOT = Path("/aistor/sjtu/hpc_stor01/home/chenguanyu")
CODE_ROOT = ACCOUNT_ROOT / "CGY_WORK/code"
# Training corpora live under ``dataset`` on the Ascend server.  ``bench`` is
# retained for evaluation assets that were not part of the training transfer.
DATA_ROOT = ACCOUNT_ROOT / "CGY_WORK/dataset"
LEGACY_DATA_ROOT = ACCOUNT_ROOT / "CGY_WORK/bench"
CKPT_ROOT = ACCOUNT_ROOT / "checkpoints"
OLD_ACCOUNT = "/hpc_stor03/sjtu_home/yiwei.guo"

# Most-specific prefixes first. Dataset names and train/test splits are preserved.
PREFIXES = sorted(
    {
        f"{OLD_ACCOUNT}/remote/code/SenSE": str(CODE_ROOT / "gse_baseline/SenSE"),
        f"{OLD_ACCOUNT}/remote/code/unipase": str(CODE_ROOT / "gse_baseline/unipase"),
        f"{OLD_ACCOUNT}/remote/code/SenSE/src/S3Tokenizer/s3tokenizer/ckpts": str(CKPT_ROOT / "s3tokenizer"),
        f"{OLD_ACCOUNT}/remote/code/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x": str(CKPT_ROOT / "bigvgan_v2_24khz_100band_256x"),
        f"{OLD_ACCOUNT}/remote/code/SenSE/ckpts": str(CKPT_ROOT / "SenSE"),
        f"{OLD_ACCOUNT}/remote/code/AudioFeatExtraction/wavlm/pretrained/WavLM-Large.pt": str(CKPT_ROOT / "WavLM-Large.pt"),
        f"{OLD_ACCOUNT}/remote/code": str(CODE_ROOT),
        f"{OLD_ACCOUNT}/tools": str(CODE_ROOT),
        f"{OLD_ACCOUNT}/datasets": str(DATA_ROOT),
        "/home/qh/WorkPlace/qh/1_CKPT": str(CKPT_ROOT),
        "/home/qh/WorkPlace/qh/hf_cache": str(CKPT_ROOT / "hf_cache"),
        "/home/qh/WorkPlace/Dream-GSR": str(REPO_ROOT),
        "/root/autodl-fs/1_CKPT/audio_codecs/wavtokenizer/wavtokenizer_large_speech_320_v2.ckpt": str(CKPT_ROOT / "WavTokenizer-large-speech-75token/wavtokenizer_large_speech_320_v2.ckpt"),
        "/root/autodl-fs/1_CKPT/audio_codecs/wavtokenizer/wavtokenizer_large_speech_320_24k_4096.yaml": str(REPO_ROOT / "third_party/wavtokenizer/configs/wavtokenizer_large_speech_320_24k_4096.yaml"),
        "/root/autodl-fs/1_CKPT/audio_codecs/wavtokenizer/wavtokenizer_small_speech_320_24k_4096.yaml": str(REPO_ROOT / "third_party/wavtokenizer/configs/wavtokenizer_small_speech_320_24k_4096.yaml"),
        "/root/autodl-fs/1_CKPT": str(CKPT_ROOT),
        "/root/1_CKPT": str(CKPT_ROOT),
        "/root/autodl-fs/1_WORK/Dream_GSR": str(REPO_ROOT),
        "/root/Dream_GSR": str(REPO_ROOT),
        "/root/enhance-dream-multicond": str(REPO_ROOT),
        "/root/miniconda3/envs/train_dream/bin/python": "python",
        "/root/1_DATA/DATA_48k/train/LSR/LibriTTS_R": str(DATA_ROOT / "LibriTTS-R"),
        "/root/1_DATA/DATA_48k/train/HSR/VCTK": str(DATA_ROOT / "VCTK-Corpus"),
        "/root/1_DATA/DATA_48k/train/HSR/VB-Demand": str(DATA_ROOT / "VB-Demand"),
        "/root/1_DATA/DATA_48k/train/HSR/hifitts2_48k": str(DATA_ROOT / "hifitts2_48k"),
        "/root/1_DATA/DATA_48k/train/HSR/hi_fi_tts_v0": str(DATA_ROOT / "hi_fi_tts_v0"),
        "/root/1_DATA/DATA_48k/noisy_RIR/dns5_datasets_fullband": str(DATA_ROOT / "DNS-Challenge/datasets_fullband"),
        "/root/1_DATA/DATA_48k/noisy_RIR/Demand": str(DATA_ROOT / "DEMAND"),
        "/root/1_DATA/DATA_48k/noisy_RIR": str(DATA_ROOT),
        "/root/1_DATA/DATA_48k/restoration-assets/Demand": str(DATA_ROOT / "DEMAND"),
        "/root/1_DATA/DATA_48k/restoration-assets": str(DATA_ROOT),
        "/root/1_DATA/DATA_48k": str(DATA_ROOT),
        "/root/1_DATA/VCTK": str(DATA_ROOT / "VCTK-Corpus"),
        "/root/1_DATA": str(DATA_ROOT),
    }.items(),
    key=lambda item: len(item[0]),
    reverse=True,
)

# The first migration pass incorrectly placed these transferred corpora under
# ``CGY_WORK/bench``.  Keep this list explicit: some evaluation-only assets
# still legitimately live in ``bench`` and must not be moved by a blanket
# replacement.
MIGRATED_DATASET_NAMES = (
    "AISHELL-3",
    "DEMAND",
    "DNS-Challenge",
    "ESD",
    "FSD50K",
    "LJSpeech-1.1",
    "LibriTTS-R",
    "MLS",
    "MusicCaps",
    "RIRS_NOISES",
    "VCTK-Corpus",
    "aatc_testset_v1_release",
    "common_voice_15_0",
    "expresso",
    "gigaspeech",
    "urgent2026_test",
    "urgent26_track1_universal_se",
    "wham_noise",
)
CURRENT_DATASET_PREFIXES = sorted(
    [
        (
            str(LEGACY_DATA_ROOT / name),
            str(DATA_ROOT / name),
        )
        for name in MIGRATED_DATASET_NAMES
    ]
    + [
        (
            str(LEGACY_DATA_ROOT / "LJSpeech/LJSpeech-1.1"),
            str(DATA_ROOT / "LJSpeech-1.1"),
        )
    ],
    key=lambda item: len(item[0]),
    reverse=True,
)
PATH_PREFIXES = CURRENT_DATASET_PREFIXES + PREFIXES
RELATIVE_WEIGHTS = {
    "Dream-org/Dream-v0-Instruct-7B": CKPT_ROOT / "models/Dream-v0-Instruct-7B",
    "Dream-org/Dream-v0-Base-7B": CKPT_ROOT / "models/Dream-v0-Base-7B",
    "ckpts/WavLM-Large.pt": CKPT_ROOT / "WavLM-Large.pt",
    "ckpts/whisper": CKPT_ROOT / "whisper",
    "ckpts/WavTokenizer-large-speech-75token": CKPT_ROOT / "WavTokenizer-large-speech-75token",
    "evaluation/espnet": CKPT_ROOT / "espnet",
}
LINKS = {
    CKPT_ROOT / "models/Dream-v0-Instruct-7B": REPO_ROOT / "Dream-org/Dream-v0-Instruct-7B",
    CKPT_ROOT / "WavTokenizer-large-speech-75token": REPO_ROOT / "ckpts/WavTokenizer-large-speech-75token",
    CKPT_ROOT / "whisper": REPO_ROOT / "ckpts/whisper",
    CKPT_ROOT / "WavLM-Large.pt": CODE_ROOT / "AudioFeatExtraction/wavlm/pretrained/WavLM-Large.pt",
    CKPT_ROOT / "SenSE": CODE_ROOT / "gse_baseline/SenSE/ckpts",
    CKPT_ROOT / "s3tokenizer": CODE_ROOT / "gse_baseline/SenSE/src/S3Tokenizer/s3tokenizer/ckpts",
    CKPT_ROOT / "bigvgan_v2_24khz_100band_256x": CODE_ROOT / "gse_baseline/SenSE/src/sense/checkpoints/bigvgan_v2_24khz_100band_256x",
    CKPT_ROOT / "espnet": REPO_ROOT / "evaluation/espnet",
    CKPT_ROOT / "audio_metrics/DNSMOS": REPO_ROOT / "evaluation/DNSMOS",
    CKPT_ROOT / "audio_metrics/NISQA": REPO_ROOT / "evaluation/NISQA/weights",
    CODE_ROOT / "sure-evaluation": ACCOUNT_ROOT / "CGY_WORK/tools/sure-evaluation",
}


def replace_prefixes(value: str) -> str:
    for old, new in PATH_PREFIXES:
        value = value.replace(old, new)
    return value


def relocate_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: relocate_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [relocate_value(item) for item in value]
    if not isinstance(value, str):
        return value
    if not any(marker in value for marker in (OLD_ACCOUNT, str(LEGACY_DATA_ROOT), "/root/", "/home/qh/", "Dream-org/", "ckpts/", "evaluation/espnet/")):
        return value
    if value.startswith("/"):
        for old, new in PATH_PREFIXES:
            if value == old or value.startswith(old + "/"):
                value = new + value[len(old):]
                break
    else:
        value = replace_prefixes(value)
    for old, new in RELATIVE_WEIGHTS.items():
        for prefix in (old, str(REPO_ROOT / old)):
            if value == prefix or value.startswith(prefix + "/"):
                return str(new) + value[len(prefix):]
    return value


def relocate_json_text(original: str) -> str:
    """Preserve whitespace, ordering and numeric formatting in large manifests."""
    if not any(marker in original for marker in (OLD_ACCOUNT, str(LEGACY_DATA_ROOT), "/root/", "/home/qh/", "Dream-org/", "ckpts/", "evaluation/espnet/")):
        return original
    payload = json.loads(original)
    changes: dict[str, str] = {}

    def visit(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: visit(item) for key, item in value.items()}
        elif isinstance(value, list):
            return [visit(item) for item in value]
        elif isinstance(value, str):
            updated = relocate_value(value)
            if value != updated:
                changes[value] = updated
            return updated
        return value

    updated_payload = visit(payload)
    for old, new in changes.items():
        for ensure_ascii in (True, False):
            original = original.replace(json.dumps(old, ensure_ascii=ensure_ascii), json.dumps(new, ensure_ascii=ensure_ascii))
    assert json.loads(original) == updated_payload
    return original


def runtime_files(root: Path) -> list[Path]:
    files = set(root.glob("*.md"))
    files.update(root.glob("*.py"))
    files.update(root.glob("*.sh"))
    for folder in ("configs", "enhance_dream", "enhance_ar", "online_degrade_pairs", "scripts", "tests"):
        for path in (root / folder).rglob("*"):
            if path.suffix in {".py", ".sh", ".yaml", ".yml", ".md", ".json", ".jsonl"}:
                files.add(path)
    for path in (root / "evaluation").iterdir():
        if path.suffix in {".py", ".sh", ".md"}:
            files.add(path)
    # Only run configs/SCPs are inputs. Logs, scores and listening-demo metadata
    # describe past experiments and must not be rewritten as current evidence.
    files.update((root / "runs").glob("*/config.json"))
    for folder in ("runs", "outputs"):
        files.update((root / folder).rglob("*.scp"))
        files.update((root / folder).rglob("*.py"))
        files.update((root / folder).rglob("*.sh"))
    files.update((root / "third_party").rglob("*.py"))
    files.update((root / "third_party").rglob("*.yaml"))
    files.update((root / "third_party").rglob("*.md"))
    return sorted(path for path in files if path.is_file() and not path.is_symlink() and path.name != "relocate_paths.py")


def migrate_file(path: Path, *, apply: bool, backup_root: Path | None) -> bool:
    # Stream JSONL (multi-GB ASR manifests) rather than holding it in memory.
    fd, staging = tempfile.mkstemp(prefix=".relocate-", dir=path.parent)
    changed = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as output:
            with path.open(encoding="utf-8", newline="") as source:
                if path.suffix == ".json":
                    original = source.read()
                    updated = relocate_json_text(original)
                    changed = original != updated
                    output.write(updated)
                elif path.suffix == ".jsonl":
                    for line in source:
                        if not line.strip():
                            output.write(line)
                            continue
                        updated = relocate_json_text(line)
                        changed |= line != updated
                        output.write(updated)
                else:
                    for line in source:
                        updated = replace_prefixes(line)
                        changed |= line != updated
                        output.write(updated)
        if changed and apply:
            assert backup_root is not None
            backup = backup_root / path.relative_to(REPO_ROOT)
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
            shutil.copymode(path, staging)
            os.replace(staging, path)
        return changed
    finally:
        if os.path.exists(staging):
            os.unlink(staging)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Default is dry-run; originals are backed up on apply.")
    args = parser.parse_args()
    backup_root = None
    if args.apply:
        (REPO_ROOT / "tmp").mkdir(exist_ok=True)
        backup_root = Path(tempfile.mkdtemp(prefix="path-migration-backup-", dir=REPO_ROOT / "tmp"))
        print(f"BACKUP {backup_root}", flush=True)
    changed_files = []
    for path in runtime_files(REPO_ROOT):
        if migrate_file(path, apply=args.apply, backup_root=backup_root):
            changed_files.append(str(path.relative_to(REPO_ROOT)))
            print(f"{'UPDATED' if args.apply else 'WOULD_UPDATE'} {path.relative_to(REPO_ROOT)}", flush=True)
    for link, target in LINKS.items():
        if os.path.lexists(link):
            if link.is_symlink() and Path(os.readlink(link)) == target:
                continue
            raise FileExistsError(f"Refusing to overwrite existing checkpoint/code entry: {link}")
        if not target.exists():
            print(f"MISSING_LINK_SOURCE {target}", flush=True)
            continue
        if args.apply:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target, target_is_directory=target.is_dir())
        print(f"{'LINKED' if args.apply else 'WOULD_LINK'} {link} -> {target}", flush=True)
    for folder in ("ckpts", "outputs", "_smoke_aatc_delta_cacc"):
        for path in (REPO_ROOT / folder).rglob("*"):
            if not path.is_symlink():
                continue
            old = os.readlink(path)
            new = replace_prefixes(old)
            if old == new:
                continue
            if args.apply:
                assert backup_root is not None
                backup = backup_root / path.relative_to(REPO_ROOT)
                backup.parent.mkdir(parents=True, exist_ok=True)
                backup.symlink_to(old)
                path.unlink()
                path.symlink_to(new)
            print(f"{'RELINKED' if args.apply else 'WOULD_RELINK'} {path.relative_to(REPO_ROOT)} -> {new}", flush=True)
    print(f"FILES_CHANGED {len(changed_files)}", flush=True)


if __name__ == "__main__":
    main()
