#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    import yaml
except ImportError as exc:
    raise SystemExit("pyyaml is required for readiness checks: pip install pyyaml") from exc


AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aif", ".aiff"}
QH_ROOT = Path("/home/qh/WorkPlace/qh")


def count_audio(path: Path) -> int:
    if path.is_file():
        return int(path.suffix.lower() in AUDIO_EXTS)
    if not path.is_dir():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file() and item.suffix.lower() in AUDIO_EXTS)


def check_file(path: Path, label: str, min_bytes: int = 1) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"missing {label}: {path}"
    size = path.stat().st_size
    if size < min_bytes:
        return False, f"too small {label}: {path} ({size} bytes)"
    return True, f"OK {label}: {path} ({size:,} bytes)"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"Config is not a mapping: {path}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local Dream-GSR readiness.")
    parser.add_argument("--config", default="configs/train_local.yaml")
    args = parser.parse_args()

    config_path = Path(args.config).expanduser()
    config = load_config(config_path)
    checks: list[tuple[bool, str]] = []

    dream_dir = Path(config["dream_path"])
    index_path = dream_dir / "model.safetensors.index.json"
    ok, msg = check_file(index_path, "Dream index")
    checks.append((ok, msg))
    dream_shards: list[str] = []
    if ok:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        dream_shards = sorted(set(index.get("weight_map", {}).values()))
    for shard in dream_shards:
        checks.append(check_file(dream_dir / shard, f"Dream shard {shard}", min_bytes=1_000_000))

    wavlm_dir = Path(config["wavlm_path"])
    checks.append(check_file(wavlm_dir / "config.json", "WavLM config"))
    checks.append(check_file(wavlm_dir / "preprocessor_config.json", "WavLM preprocessor config"))
    checks.append(check_file(wavlm_dir / "pytorch_model.bin", "WavLM weights", min_bytes=1_000_000))

    checks.append(check_file(Path(config["wavtokenizer_config"]), "WavTokenizer config"))
    checks.append(check_file(Path(config["wavtokenizer_ckpt"]), "WavTokenizer checkpoint", min_bytes=1_000_000))

    output_dir = Path(config["output_dir"])
    output_ok = str(output_dir).startswith(str(QH_ROOT))
    checks.append((output_ok, f"{'OK' if output_ok else 'BAD'} output_dir under {QH_ROOT}: {output_dir}"))

    print(f"Config: {config_path}")
    print("\nModel checks:")
    for ok, msg in checks:
        prefix = "[OK]" if ok else "[FAIL]"
        print(f"{prefix} {msg}")

    print("\nDataset checks:")
    dataset_ok = True
    for key in ("clean_audio", "noise_audio", "rir_audio"):
        total = 0
        paths = config.get(key) or []
        for path_like in paths:
            path = Path(path_like)
            count = count_audio(path)
            total += count
            exists = path.exists()
            dataset_ok = dataset_ok and exists and count > 0
            prefix = "[OK]" if exists and count > 0 else "[FAIL]"
            print(f"{prefix} {key}: {path} ({count:,} audio files)")
        print(f"  total {key}: {total:,}")

    all_ok = all(ok for ok, _ in checks) and dataset_ok
    print("\nReady:", "yes" if all_ok else "no")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
