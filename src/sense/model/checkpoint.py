from __future__ import annotations

from pathlib import Path

import torch


def load_pretrained_cfm(model: torch.nn.Module, checkpoint_path: str | Path) -> None:
    """Initialize a CFM from SenSE EMA safetensors or a Trainer checkpoint."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"CFM checkpoint not found: {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(path), device="cpu")
    else:
        raw = torch.load(str(path), map_location="cpu", weights_only=True)
        raw = raw.get("ema_model_state_dict", raw.get("model_state_dict", raw))
    state = {
        key.removeprefix("ema_model."): value
        for key, value in raw.items()
        if key not in {"initted", "step", "update"}
    }
    for key in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
        state.pop(key, None)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [key for key in missing if "mel_spec" not in key]
    unexpected = [key for key in unexpected if key not in {"initted", "step", "update"}]
    if missing or unexpected:
        raise RuntimeError(f"Incompatible CFM checkpoint; missing={missing}, unexpected={unexpected}")
