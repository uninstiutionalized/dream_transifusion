"""Device helpers shared by CUDA and Ascend NPU execution paths.

The project historically used CUDA literals throughout the training and
evaluation code.  Ascend's ``torch_npu`` exposes the same PyTorch device API
under ``npu`` but does not provide every ``torch.cuda`` helper.  Keeping the
small compatibility surface here avoids scattering backend checks through
model code while preserving CUDA behaviour.
"""

from __future__ import annotations

import random
from typing import Any

import torch


_NPU_IMPORT_ATTEMPTED = False


def ensure_npu_imported() -> bool:
    """Import ``torch_npu`` once so the ``npu`` device is registered.

    CPU-only development environments do not install torch_npu, so absence of
    the package is intentionally treated as a normal condition.
    """

    global _NPU_IMPORT_ATTEMPTED
    if _NPU_IMPORT_ATTEMPTED:
        return hasattr(torch, "npu")
    _NPU_IMPORT_ATTEMPTED = True
    try:
        import torch_npu  # noqa: F401
    except (ImportError, ModuleNotFoundError):
        return hasattr(torch, "npu")
    return hasattr(torch, "npu")


def npu_available() -> bool:
    ensure_npu_imported()
    npu = getattr(torch, "npu", None)
    checker = getattr(npu, "is_available", None)
    if checker is None:
        return False
    try:
        return bool(checker())
    except Exception:
        return False


def cuda_available() -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(value: str | torch.device | None = "auto") -> torch.device:
    """Resolve a user-facing device value, preferring NPU on Ascend hosts.

    ``cuda`` is accepted as a migration alias when CUDA is unavailable and an
    NPU is present.  This lets old run configs continue to work in the Ascend
    image; explicit ``npu``/``npu:0`` remains available for clarity.
    """

    requested = "auto" if value is None else str(value).strip().lower()
    if requested in {"", "auto"}:
        if npu_available():
            return torch.device("npu:0")
        if cuda_available():
            return torch.device("cuda:0")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested.startswith("cuda") and not cuda_available() and npu_available():
        return torch.device("npu:0")
    if requested.startswith("npu"):
        if not npu_available():
            raise RuntimeError("NPU requested but torch_npu/Ascend runtime is unavailable")
        return torch.device(requested)
    if requested.startswith("cuda") and not cuda_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return torch.device(requested)


def is_accelerator_device(device: str | torch.device) -> bool:
    return torch.device(device).type in {"cuda", "npu", "mps"}


def set_device(device: str | torch.device) -> torch.device:
    """Set the active device where the backend supports an explicit setter."""

    resolved = torch.device(device)
    if resolved.type == "cuda":
        torch.cuda.set_device(resolved)
    elif resolved.type == "npu":
        npu = getattr(torch, "npu", None)
        setter = getattr(npu, "set_device", None)
        if setter is not None:
            setter(resolved)
    return resolved


def manual_seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if cuda_available():
        torch.cuda.manual_seed_all(seed)
    if npu_available():
        npu = getattr(torch, "npu", None)
        setter = getattr(npu, "manual_seed_all", None)
        if setter is not None:
            setter(seed)


def get_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"torch": torch.get_rng_state(), "cuda": None, "npu": None}
    if cuda_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if npu_available():
        npu = getattr(torch, "npu", None)
        getter = getattr(npu, "get_rng_state_all", None)
        if getter is None:
            getter = getattr(npu, "get_rng_state", None)
        if getter is not None:
            state["npu"] = getter()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"])
    if cuda_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    if npu_available() and state.get("npu") is not None:
        npu = getattr(torch, "npu", None)
        setter = getattr(npu, "set_rng_state_all", None)
        if setter is None:
            setter = getattr(npu, "set_rng_state", None)
        if setter is not None:
            setter(state["npu"])


def empty_cache() -> None:
    if cuda_available():
        torch.cuda.empty_cache()
    if npu_available():
        empty = getattr(getattr(torch, "npu", None), "empty_cache", None)
        if empty is not None:
            empty()


def is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    text = str(exc).lower()
    return "out of memory" in text or "memory limit" in text or "resource exhausted" in text
