"""Runtime device audits for Dream-GSR's Dream+DiT path."""

from __future__ import annotations

from typing import Any

import torch


def _device_matches(actual: str, expected: str) -> bool:
    """Treat ``npu`` and ``npu:0`` as equivalent when no index was requested."""

    actual_device = torch.device(actual)
    expected_device = torch.device(expected)
    if actual_device.type != expected_device.type:
        return False
    return expected_device.index is None or actual_device.index == expected_device.index


def module_device_summary(module: torch.nn.Module | None) -> dict[str, Any]:
    """Summarize parameter/buffer placement without synchronizing activations."""

    if module is None or not isinstance(module, torch.nn.Module):
        return {"present": False, "parameter_devices": [], "buffer_devices": []}
    parameters = list(module.parameters())
    buffers = list(module.buffers())
    parameter_devices = sorted({str(parameter.device) for parameter in parameters})
    buffer_devices = sorted({str(buffer.device) for buffer in buffers})
    return {
        "present": True,
        "parameter_devices": parameter_devices,
        "buffer_devices": buffer_devices,
        "parameters": sum(parameter.numel() for parameter in parameters),
        "trainable_parameters": sum(
            parameter.numel() for parameter in parameters if parameter.requires_grad
        ),
    }


def dream_device_audit(
    model: torch.nn.Module,
    *,
    tokenizer: torch.nn.Module | None = None,
    expected_device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Report placement of the major Dream, condition, and target modules.

    This is intentionally a parameter/buffer audit.  It does not claim that a
    lazy DSP frontend is active until the frontend records its first call.
    Callers should merge the returned ``frontend`` entries after a forward.
    """

    condition = getattr(model, "condition_encoder", None)
    semantic = getattr(condition, "semantic_encoder", None)
    acoustic = getattr(condition, "acoustic_encoder", None)
    backbone = getattr(semantic, "wavlm", None)
    if backbone is None:
        backbone = getattr(semantic, "whisper", None)
    target = getattr(tokenizer, "model", None)
    if target is None:
        codec = getattr(tokenizer, "_codec", None)
        target = getattr(codec, "model", None)
    audit = {
        "expected_device": None if expected_device is None else str(expected_device),
        "modules": {
            "dream": module_device_summary(getattr(model, "model", model)),
            "condition_encoder": module_device_summary(condition),
            "acoustic_encoder": module_device_summary(acoustic),
            "semantic_encoder": module_device_summary(semantic),
            "semantic_backbone": module_device_summary(backbone),
            "audio_input_embeddings": module_device_summary(
                getattr(model, "audio_input_embeddings", None)
            ),
            "custom_input_embeddings": module_device_summary(
                getattr(model, "custom_input_embeddings", None)
            ),
            "audio_output_head": module_device_summary(
                getattr(model, "audio_output_head", None)
            ),
            "target_tokenizer": module_device_summary(target),
        },
    }
    expected = None if expected_device is None else str(expected_device)
    violations = {}
    if expected is not None:
        for name, summary in audit["modules"].items():
            devices = set(summary.get("parameter_devices", [])) | set(
                summary.get("buffer_devices", [])
            )
            if devices and not all(_device_matches(device, expected) for device in devices):
                violations[name] = sorted(devices)
    audit["violations"] = violations
    return audit


__all__ = ["dream_device_audit", "module_device_summary"]
