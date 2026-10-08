"""Minimal runtime check for the Ascend execution path."""

from __future__ import annotations

import torch
import torch_npu  # noqa: F401  # registers torch.npu
from accelerate import Accelerator

from enhance_dream.device import (
    get_rng_state,
    is_oom_error,
    manual_seed_all,
    resolve_device,
    set_device,
    set_rng_state,
)


def main() -> None:
    print("TORCH", torch.__version__, flush=True)
    print("TORCH_NPU", getattr(torch_npu, "__version__", "unknown"), flush=True)
    print("NPU_AVAILABLE", torch.npu.is_available(), flush=True)
    print("RESOLVED", resolve_device("auto"), flush=True)
    print("CUDA_ALIAS", resolve_device("cuda:0"), flush=True)
    accelerator = Accelerator()
    print("ACCELERATOR", accelerator.device, flush=True)
    device = set_device(resolve_device("auto"))
    value = torch.ones(4, device=device)
    print("TENSOR", value.device, float(value.sum().cpu()), flush=True)
    model = torch.nn.Linear(4, 2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model, optimizer = accelerator.prepare(model, optimizer)
    prediction = model(torch.ones(2, 4, device=device))
    loss = prediction.square().mean()
    accelerator.backward(loss)
    optimizer.step()
    print("TRAIN_STEP", prediction.device, float(loss.detach().cpu()), flush=True)
    manual_seed_all(123)
    _ = torch.rand(4, device=device)
    state = get_rng_state()
    expected = torch.rand(4, device=device)
    set_rng_state(state)
    actual = torch.rand(4, device=device)
    print("RNG_RESTORE", bool(torch.equal(expected.cpu(), actual.cpu())), flush=True)
    print("OOM_TEXT", is_oom_error(RuntimeError("NPU out of memory")), flush=True)
    import train

    train.set_seed(7)
    print("TRAIN_IMPORT_OK", train.__name__, flush=True)


if __name__ == "__main__":
    main()
