"""Exercise a full training recipe with isolated output and short step limits.

Synthetic audio is used by default.  ``--production-data`` instead inherits the
recipe's real data config so the same check also covers migrated corpora.
Overrides, logs and checkpoints stay in a new tmp directory.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def make_fixtures(root: Path, sample_rate: int, max_seconds: float) -> Path:
    audio_root = root / "audio"
    audio_root.mkdir()
    index_root = root / "duration_index"
    index_root.mkdir()
    rng = np.random.default_rng(42)
    durations = {}
    for i, fraction in enumerate((0.2, 0.4, 0.55, 0.7, 0.85, 1.0)):
        duration = max(0.5, max_seconds * fraction)
        t = np.arange(round(sample_rate * duration), dtype=np.float32) / sample_rate
        signal = 0.15 * np.sin(2 * np.pi * (120 + i * 30) * t)
        signal += 0.05 * np.sin(2 * np.pi * (240 + i * 20) * t)
        signal += rng.normal(0, 0.005, t.size).astype(np.float32)
        name = f"clean-{i}.wav"
        sf.write(audio_root / name, signal, sample_rate)
        durations[name] = len(signal) / sample_rate
    sf.write(audio_root / "noise.wav", rng.normal(0, 0.1, sample_rate * 12), sample_rate)
    rir_time = np.arange(round(sample_rate * 0.25)) / sample_rate
    rir = rng.normal(0, 0.02, rir_time.size) * np.exp(-30 * rir_time)
    rir[0] = 1.0
    sf.write(audio_root / "rir.wav", rir, sample_rate)
    for name, files in (("startup_clean", list(durations)), ("startup_noise", ["noise.wav"]), ("startup_rir", ["rir.wav"])):
        write_json(root / f"{name}.json", {"name": name, "root": str(audio_root), "files": files, "num_files": len(files)})
    write_json(index_root / "startup_clean.durations.json", {"durations": durations})
    data = {"samples_per_epoch": 64}
    for kind in ("clean", "noise", "rir"):
        name = f"startup_{kind}"
        data[f"{kind}_sources"] = [{"name": name, "type": "filelist", "filelist": str(root / f"{name}.json"), "weight": 1.0}]
    path = root / "data.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument(
        "--num-processes",
        type=int,
        default=1,
        help="Number of local Accelerate workers. Values greater than one exercise DDP.",
    )
    parser.add_argument(
        "--production-data",
        action="store_true",
        help="Use the recipe's configured clean/noise/RIR sources instead of generated fixtures.",
    )
    cli = parser.parse_args()
    if cli.steps < 1:
        parser.error("--steps must be positive")
    if cli.num_processes < 1:
        parser.error("--num-processes must be positive")

    from train import _build_parser, _load_config_defaults, load_resume_checkpoint

    source = Path(cli.config).resolve()
    recipe = _load_config_defaults(str(source), _build_parser())
    tmp = REPO_ROOT / "tmp"
    tmp.mkdir(exist_ok=True)
    data_label = "production-" if cli.production_data else ""
    ddp_label = f"ddp{cli.num_processes}-" if cli.num_processes > 1 else ""
    prefix = f"ascend-training-{data_label}{ddp_label}"
    root = Path(tempfile.mkdtemp(prefix=prefix, dir=tmp))
    controller_log = root / "controller.log"

    def controller_print(*values: object) -> None:
        message = " ".join(str(value) for value in values)
        print(message, flush=True)
        with controller_log.open("a", encoding="utf-8") as log:
            log.write(message + "\n")
            log.flush()

    original_excepthook = sys.excepthook

    def persist_unhandled_exception(exc_type: type[BaseException], exc: BaseException, tb: object) -> None:
        with controller_log.open("a", encoding="utf-8") as log:
            traceback.print_exception(exc_type, exc, tb, file=log)
        original_excepthook(exc_type, exc, tb)

    sys.excepthook = persist_unhandled_exception
    controller_print("STARTUP_ARTIFACTS", root)
    if cli.production_data:
        controller_print("PRODUCTION_DATA", recipe.get("data_config"))
    else:
        controller_print("SYNTHETIC_FIXTURES_ONLY", "production manifests are unchanged")
        data = make_fixtures(root, int(recipe.get("sample_rate", 24000)), float(recipe.get("seconds", 3)))
    overrides = {
        "extends": str(source),
        "output_dir": str(root / "runs"),
        "run_name": "full-model-startup",
        "report_to": "none",
        "resume": None,
        "max_steps": cli.steps,
        "save_every": 0,
        "log_every": 1,
        "progress_every": 1,
        "asr_probability": 0.0,
        "asr_sources": None,
        "valid_clean_audio": None,
    }
    if not cli.production_data:
        overrides["data_config"] = str(data)
        overrides["duration_index_dir"] = str(root / "duration_index")
    config = root / "train.yaml"
    config.write_text(yaml.safe_dump(overrides), encoding="utf-8")
    effective = _load_config_defaults(str(config), _build_parser())
    write_json(root / "effective_recipe.json", effective)
    observed_steps = []
    pattern = re.compile(r"(?:^|\[[^]]+\]:)step=(\d+) loss=(\S+).* nf=(\S+)")
    train_command = [sys.executable, "-u", str(REPO_ROOT / "train.py"), "--config", str(config)]
    if cli.num_processes > 1:
        train_command = [
            sys.executable,
            "-m",
            "accelerate.commands.launch",
            "--multi_gpu",
            "--num_processes",
            str(cli.num_processes),
            "--num_machines",
            "1",
            "--main_process_port",
            "29500",
            "--tee",
            "3",
            "--log_dir",
            str(root / "accelerate_logs"),
            *train_command[2:],
        ]
    controller_print("TRAIN_COMMAND", " ".join(train_command))
    with (root / "train.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            train_command,
            cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            match = pattern.search(line)
            if match:
                step, loss, nonfinite = match.groups()
                observed_steps.append({"step": int(step), "loss": float(loss), "nonfinite_logits": float(nonfinite)})
        code = process.wait()
    controller_print("TRAIN_EXIT_CODE", code)
    if code:
        raise SystemExit(code)
    if len(observed_steps) != cli.steps:
        raise RuntimeError(f"Expected {cli.steps} optimizer steps, observed {observed_steps}")
    if any(not math.isfinite(row["loss"]) or row["nonfinite_logits"] != 0 for row in observed_steps):
        raise RuntimeError(f"Nonfinite training output: {observed_steps}")
    checkpoint, resolved = load_resume_checkpoint(root / "runs/full-model-startup/latest.pt")
    assert checkpoint["step"] == cli.steps
    assert checkpoint["optimizer"]["state"], "Optimizer never updated"
    for name, tensor in checkpoint["model_trainable"].items():
        if not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(f"Nonfinite checkpoint parameter: {name}")
    result = {
        "source_config": str(source),
        "synthetic_data": not cli.production_data,
        "num_processes": cli.num_processes,
        "accelerate_log_dir": str(root / "accelerate_logs") if cli.num_processes > 1 else None,
        "steps": observed_steps,
        "checkpoint": str(resolved),
    }
    write_json(root / "result.json", result)
    controller_print("FULL_MODEL_TRAINING_OK", json.dumps(result))


if __name__ == "__main__":
    main()
